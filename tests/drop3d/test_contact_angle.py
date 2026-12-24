"""Tests for the static sessile contact-angle module.

Every profile here is **analytic**, generated from a known circle or ellipse
cross-section with the contact angle built in, so the expected answer comes from
the generating geometry and never from a fit.  The module is then asked to
recover it.  Two fixture families are used:

* an exact **spherical cap** (the model the circle method actually assumes), and
* an exact **elliptic cap**, which the circle method does *not* assume.  It is
  included because it is the honest test of the adopted method's stated
  limitation: the recovered angle drifts by a bounded amount as the section
  becomes less circular, and the drift is measured here rather than assumed.

Cases are run both without noise and with sub-pixel pixel noise on the sampled
coordinates.

**These tests say nothing about real photographs.**  Segmentation, specular
reflection, a partially occluded apex and a tilted substrate are all upstream of
this module and are not modelled.  A passing result means the geometry, the
side convention and the refusal logic are right, not that the method is accurate
on a camera image.
"""

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from drop3d.contact_angle import (  # noqa: E402
    MAX_RMS_FRAC,
    REJECT_BAD_PROFILE,
    REJECT_BASELINE,
    REJECT_DEGENERATE_PROFILE,
    REJECT_NON_CONVERGENT,
    REJECT_ONE_SIDED,
    REJECT_POOR_FIT,
    REJECT_TOO_FEW_POINTS,
    REJECT_UNSUPPORTED_METHOD,
    ContactAngleResult,
    SideFit,
    measure_contact,
    measure_side,
)

ALL_REJECT_CODES = (
    REJECT_TOO_FEW_POINTS,
    REJECT_BAD_PROFILE,
    REJECT_DEGENERATE_PROFILE,
    REJECT_BASELINE,
    REJECT_NON_CONVERGENT,
    REJECT_POOR_FIT,
    REJECT_ONE_SIDED,
    REJECT_UNSUPPORTED_METHOD,
)


# ------------------------------------------------------------- analytic fixtures
def _circle_branch(theta_deg, radius_px, n=140, phi_margin=0.0, noise=0.0, seed=0):
    """One branch of an exact spherical cap, sampled from apex to contact.

    ``radius_px`` is the contact radius.  The sphere has
    ``a = R / sin(theta)``, centre ``z_c = -R / tan(theta)``, and the sampled arc
    ends exactly on ``z = 0``.  The branch is returned signed, with ``r <= 0``
    for the left side and ``r >= 0`` for the right.
    """
    theta = math.radians(float(theta_deg))
    a = float(radius_px) / math.sin(theta)
    z_c = -float(radius_px) / math.tan(theta)
    phi = np.linspace(float(phi_margin), theta, int(n))
    r = a * np.sin(phi)
    z = z_c + a * np.cos(phi)
    if noise:
        rng = np.random.default_rng(seed)
        r = r + rng.normal(0.0, float(noise), r.shape)
        z = z + rng.normal(0.0, float(noise), z.shape)
    return r, z


def _circle_cap(theta_deg, radius_px, **kwargs):
    """Left and right branches of an exact spherical cap."""
    r, z = _circle_branch(theta_deg, radius_px, **kwargs)
    return (np.column_stack([-r, z]), np.column_stack([r, z]))


def _ellipse_cap(theta_deg, radius_px, aspect, n=140, noise=0.0, seed=0):
    """An exact elliptic cap whose contact tangent makes ``theta_deg`` to the substrate.

    The ellipse has semi-axes ``A`` (radial) and ``B`` (vertical) with
    ``A / B = aspect`` and centre ``z_c = -B cos t_c``.  The contact parameter
    ``t_c`` is chosen so that the tangent at the contact point is exactly
    ``theta_deg``; the returned third value is that angle recomputed from the
    analytic geometry, i.e. the truth the fit must approach.  It is *not* the
    circle fit's output.
    """
    theta = math.radians(float(theta_deg))
    t_c = math.atan2(float(aspect) * math.sin(theta), math.cos(theta))
    a = float(radius_px) / math.sin(t_c)
    b = a / float(aspect)
    z_c = -b * math.cos(t_c)
    phi = np.linspace(0.0, t_c, int(n))
    r = a * np.sin(phi)
    z = z_c + b * np.cos(phi)
    if noise:
        rng = np.random.default_rng(seed)
        r = r + rng.normal(0.0, float(noise), r.shape)
        z = z + rng.normal(0.0, float(noise), z.shape)
    truth = math.degrees(math.atan2(b * math.sin(t_c), a * math.cos(t_c)))
    return (np.column_stack([-r, z]), np.column_stack([r, z]), truth)


def _bumped_right_branch(theta_deg=60.0, radius_px=100.0, amplitude=20.0, n=140):
    """A cap with a deliberate, non-circular bulge of known amplitude."""
    r, z = _circle_branch(theta_deg, radius_px, n=n)
    bump = amplitude * np.exp(-(((np.linspace(0.0, 1.0, r.size) - 0.5) / 0.12) ** 2))
    return np.column_stack([r + bump, z])


# --------------------------------------------------------------- positive cases
def test_analytic_circle_cap_recovers_60_and_120_without_noise():
    """On exact spherical caps the fit must be exact to floating-point.

    The truth is the generating angle, not the fit's output: the cap was built
    at 60 or 120 degrees and nothing about the fixture consults
    :func:`drop3d.fitting.fit_circle`.
    """
    for theta in (60.0, 120.0):
        left, right = _circle_cap(theta, 100.0)
        res = measure_contact(left, right)

        assert res.ok, (theta, res.error_code, res.warnings)
        assert res.angle_deg is not None
        assert abs(res.angle_deg - theta) < 1e-6, (theta, res.angle_deg)
        assert abs(res.left.angle_deg - theta) < 1e-6
        assert abs(res.right.angle_deg - theta) < 1e-6
        assert res.left.rms_px < 1e-6 and res.right.rms_px < 1e-6


def test_analytic_circle_cap_recovers_60_and_120_with_pixel_noise():
    """Half a pixel of coordinate noise must not move the answer by a degree."""
    for theta in (60.0, 120.0):
        worst = 0.0
        for seed in range(8):
            left, right = _circle_cap(theta, 100.0, noise=0.5, seed=seed)
            res = measure_contact(left, right)
            assert res.ok, (theta, seed, res.error_code)
            worst = max(worst, abs(res.angle_deg - theta))
        assert worst < 1.0, f"theta={theta}: worst error {worst:.3f} deg at 0.5 px noise"


def test_analytic_ellipse_cross_section_recovers_contact_angle_within_circle_bias():
    """An elliptic cap: the truth is the analytic tangent, the method is a circle.

    The circle method is *not* supposed to be exact here; this test pins the
    size of the known bias so a regression that makes it worse is caught.  A
    2% aspect ratio must stay under a degree, a 5% one under 2.5 degrees.
    """
    for aspect, tol, noise in ((1.02, 1.0, 0.0), (1.05, 2.5, 0.0), (1.05, 3.0, 0.4)):
        for theta in (60.0, 120.0):
            left, right, truth = _ellipse_cap(theta, 100.0, aspect, noise=noise, seed=3)
            assert abs(truth - theta) < 1e-9, "fixture did not build the intended tangent"
            res = measure_contact(left, right)
            assert res.ok, (aspect, theta, res.error_code)
            # the method bias is a *bias*, so both sides drift the same way and
            # the mean must not drift twice as far.
            assert abs(res.angle_deg - truth) < tol, (
                f"aspect={aspect} theta={theta}: got {res.angle_deg:.3f} vs {truth:.3f}"
            )


def test_hydrophobic_angle_stays_above_90():
    """120 degrees must not be folded to 60 by an abs() of the tangent."""
    left, right = _circle_cap(120.0, 100.0)
    res = measure_contact(left, right)
    assert res.ok, res.error_code
    assert res.angle_deg > 90.0, res.angle_deg
    assert res.left.angle_deg > 90.0 and res.right.angle_deg > 90.0


def test_asymmetric_sides_are_averaged_and_both_kept():
    """A 60 deg left and a 100 deg right must average to 80 and stay visible."""
    r_left, z_left = _circle_branch(60.0, 100.0)
    left = np.column_stack([-r_left, z_left])
    right = np.column_stack(_circle_branch(100.0, 100.0))
    res = measure_contact(left, right)

    assert res.ok, (res.error_code, res.warnings)
    assert abs(res.left.angle_deg - 60.0) < 1e-6
    assert abs(res.right.angle_deg - 100.0) < 1e-6
    assert abs(res.angle_deg - 80.0) < 1e-6
    assert abs(res.asymmetry_deg - 40.0) < 1e-6


def test_contact_points_sit_on_baseline_and_on_the_correct_side():
    """Contact comes from the circle/substrate crossing, with correct signs."""
    left, right = _circle_cap(75.0, 80.0)
    res = measure_contact(left, right)
    assert res.ok, res.error_code

    rl, zl = res.left.contact_rz
    rr, zr = res.right.contact_rz
    assert rl < 0.0 < rr, (rl, rr)
    assert abs(zl) < 1e-9 and abs(zr) < 1e-9
    assert abs(abs(rl) - 80.0) < 1e-6 and abs(abs(rr) - 80.0) < 1e-6

    # a baseline offset supplied by the caller is respected and echoed back
    shifted_left = left + np.array([0.0, 4.0])
    shifted_right = right + np.array([0.0, 4.0])
    shifted = measure_contact(shifted_left, shifted_right, baseline_z=4.0)
    assert shifted.ok, shifted.error_code
    assert abs(shifted.left.contact_rz[1] - 4.0) < 1e-9
    assert abs(shifted.angle_deg - 75.0) < 1e-6


# --------------------------------------------------------------- refusal cases
def test_mirrored_branch_is_rejected_by_side_convention():
    """A right branch passed as a left branch must be refused, not mirrored.

    This is what makes the signed-r convention checkable: if the module silently
    accepted either sign the left and right angles could be swapped and the mean
    would still look plausible.
    """
    _, right = _circle_cap(60.0, 100.0)
    got = measure_side(right, "left")
    assert not got.ok
    assert got.error_code == REJECT_BAD_PROFILE

    left, _ = _circle_cap(60.0, 100.0)
    got = measure_side(left, "right")
    assert not got.ok
    assert got.error_code == REJECT_BAD_PROFILE


def test_missing_side_is_rejected_not_averaged():
    """One good side is not an answer; the result must refuse as one-sided."""
    _, right = _circle_cap(60.0, 100.0)
    for bad_left in (None, np.empty((0, 2))):
        res = measure_contact(bad_left, right)
        assert isinstance(res, ContactAngleResult)
        assert not res.ok
        assert res.angle_deg is None
        assert res.error_code == REJECT_ONE_SIDED
        assert res.left is not None and res.left.error_code == REJECT_ONE_SIDED

    # and the mirror case
    left, _ = _circle_cap(60.0, 100.0)
    res = measure_contact(left, None)
    assert not res.ok and res.error_code == REJECT_ONE_SIDED


def test_bad_baseline_offset_is_rejected():
    """A baseline that puts the profile under the substrate is a placement error."""
    left, right = _circle_cap(60.0, 100.0)
    for offset in (20.0, -20.0, 70.0):
        res = measure_contact(left, right, baseline_z=offset)
        assert not res.ok, (offset, res.angle_deg)
        assert res.error_code == REJECT_BASELINE, (offset, res.error_code)


def test_truncated_profile_that_never_reaches_substrate_is_rejected():
    """A branch that stops short of z = 0 must not be extrapolated to a contact."""
    r, z = _circle_branch(60.0, 100.0)
    keep = z > 5.0  # drop the samples nearest the contact line
    r, z = r[keep], z[keep]
    assert np.min(z) > 1.0, "fixture should stop above the substrate"
    got = measure_side(np.column_stack([r, z]), "right")
    assert not got.ok
    assert got.error_code == REJECT_BASELINE


def test_local_fit_window_uses_full_drop_span_for_baseline_tolerance():
    left, right = _circle_cap(60.0, 100.0)
    reference_span_z = float(np.ptp(np.concatenate([left[:, 1], right[:, 1]])))
    reference_span = max(
        *(
            max(float(np.ptp(branch[:, 0])), float(np.ptp(branch[:, 1])))
            for branch in (left, right)
        ),
        reference_span_z,
    )

    # A plausible 2.7 px segmentation/baseline offset is too large relative to
    # the cropped contact window, but remains within 5% of the full drop height.
    offset = 2.7
    left[:, 1] += offset
    right[:, 1] += offset
    fit_left = left[left[:, 1] <= 50.0]
    fit_right = right[right[:, 1] <= 50.0]

    cropped_only = measure_contact(fit_left, fit_right)
    assert not cropped_only.ok
    assert cropped_only.error_code == REJECT_BASELINE

    full_geometry_reference = measure_contact(
        fit_left,
        fit_right,
        baseline_reference_span_z=reference_span_z,
        baseline_reference_span=reference_span,
    )
    assert full_geometry_reference.ok, full_geometry_reference.error_code
    assert abs(full_geometry_reference.angle_deg - 60.0) < 2.0


def test_non_circular_profile_is_rejected_as_poor_fit():
    """A bulge far larger than the tolerance must be refused, not absorbed."""
    profile = _bumped_right_branch(amplitude=20.0)
    got = measure_side(profile, "right")
    assert not got.ok
    assert got.error_code == REJECT_POOR_FIT

    # the same bulge, scaled to stay inside the tolerance, is accepted
    mild = _bumped_right_branch(amplitude=5.0)
    assert measure_side(mild, "right").ok


def test_line_like_profile_is_rejected_as_degenerate():
    """A straight slanted segment fits a circle of absurd radius; refuse it."""
    r = np.linspace(0.0, 100.0, 60)
    z = 100.0 - r
    got = measure_side(np.column_stack([r, z]), "right")
    assert not got.ok
    assert got.error_code == REJECT_DEGENERATE_PROFILE


def test_unsupported_methods_are_refused_not_silently_routed():
    """line/poly/ellipse are named in the design but not adopted here."""
    _, right = _circle_cap(60.0, 100.0)
    for method in ("line", "poly", "polynomial", "ellipse", "bogus"):
        got = measure_side(right, "right", method=method)
        assert isinstance(got, SideFit)
        assert not got.ok and got.angle_deg is None
        assert got.error_code == REJECT_UNSUPPORTED_METHOD, method

    left, right = _circle_cap(60.0, 100.0)
    res = measure_contact(left, right, method="ellipse")
    assert not res.ok and res.error_code == REJECT_UNSUPPORTED_METHOD


def test_auto_method_resolves_to_circle():
    """'auto' must be an alias for 'circle', and say so."""
    left, right = _circle_cap(60.0, 100.0)
    got = measure_side(right, "right", method="auto")
    assert got.ok and got.method == "circle"
    assert any("auto" in w for w in got.warnings)

    res = measure_contact(left, right, method="auto")
    assert res.ok and res.method == "circle"
    assert abs(res.angle_deg - 60.0) < 1e-6


def test_input_gates_reject_too_few_nonfinite_and_mixed_sign():
    left, right = _circle_cap(60.0, 100.0)

    too_few = measure_side(right[:3], "right")
    assert too_few.error_code == REJECT_TOO_FEW_POINTS

    nonfinite = right.copy()
    nonfinite[5, 1] = np.nan
    assert measure_side(nonfinite, "right").error_code == REJECT_BAD_PROFILE
    nonfinite[5, 1] = np.inf
    assert measure_side(nonfinite, "right").error_code == REJECT_BAD_PROFILE

    both = np.vstack([left, right])
    assert measure_side(both, "left").error_code == REJECT_BAD_PROFILE

    assert measure_side(np.zeros((5, 3)), "left").error_code == REJECT_BAD_PROFILE


def test_degenerate_profile_is_rejected():
    """A branch with no radial or no vertical extent is not a droplet edge."""
    vertical = np.column_stack([np.full(20, 5.0), np.linspace(0.0, 20.0, 20)])
    assert measure_side(vertical, "right").error_code == REJECT_DEGENERATE_PROFILE

    horizontal = np.column_stack([np.linspace(0.0, 20.0, 20), np.zeros(20)])
    assert measure_side(horizontal, "right").error_code == REJECT_DEGENERATE_PROFILE

    assert measure_side(np.zeros((0, 2)), "right").error_code == REJECT_TOO_FEW_POINTS


def test_invalid_side_raises():
    """A bad side label is a caller error, so it raises rather than returning."""
    _, right = _circle_cap(60.0, 100.0)
    for side in ("up", "", "Left", "left ", "RIGHT", "both"):
        try:
            measure_side(right, side)
        except ValueError:
            continue
        raise AssertionError(f"side={side!r} should have raised ValueError")


# --------------------------------------------------------------- housekeeping
def test_to_dict_is_json_serialisable():
    left, right = _circle_cap(120.0, 100.0, noise=0.4, seed=1)
    res = measure_contact(left, right)
    assert res.ok, res.error_code

    for payload in (
        res.to_dict(),
        res.left.to_dict(),
        res.right.to_dict(),
        measure_contact(None, right).to_dict(),
        measure_side(right, "right", method="poly").to_dict(),
    ):
        text = json.dumps(payload, allow_nan=False)
        assert json.loads(text) == payload

    blob = res.to_dict()
    assert blob["left"]["ok"] is True and blob["right"]["ok"] is True
    assert isinstance(blob["contact_rz"][0], list)
    assert blob["warnings"] == []


def test_every_refusal_uses_a_reject_prefixed_code():
    """Hard refusals must all be distinguishable from soft warnings."""
    for code in ALL_REJECT_CODES:
        assert code.startswith("REJECT_"), code
    assert MAX_RMS_FRAC == 0.02


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    bad = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except AssertionError as e:
            bad += 1
            print(f"  FAIL  {fn.__name__}: {e}")
    print(f"{len(fns) - bad}/{len(fns)} passed")
    sys.exit(1 if bad else 0)
