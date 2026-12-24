"""Static sessile-drop contact angle from a single meridian profile.

Coordinates
-----------
Everything here is expressed in the **baseline** ``(r, z)`` frame::

    substrate plane   z = 0
    z                 increases *into* the liquid (upwards)
    r                 is signed about the symmetry axis, so the left branch has
                      ``r <= 0`` and the right branch ``r >= 0``

That signing is not cosmetic.  :func:`drop3d.fitting.angle_from_tangent`
separates left from right by the sign of the radial tangent component, so a left
branch that has been mirrored to positive ``r`` returns the supplementary
angle.  A caller holding a magnitude-only profile (``r >= 0`` on *both* branches)
must negate the left branch before calling this module.  The module refuses to
guess which convention it was handed, because a genuine right branch and a
mirrored left branch are indistinguishable from their points alone.

Only **one side at a time** is accepted per profile: a profile that straddles
the axis (mixed-sign ``r``) is rejected with :data:`REJECT_BAD_PROFILE`.

What is and is not implemented
------------------------------
Only the ``circle`` method is adopted.  A circle is fitted with
:func:`drop3d.fitting.fit_circle` and its intersection with ``z = 0`` is turned
into an angle through :func:`drop3d.fitting.circle_contact` and
:func:`drop3d.fitting.angle_from_tangent`.  ``method='auto'`` is an alias for
``circle``.  ``line`` / ``poly`` / ``ellipse`` are recognised but **not
adopted**: they return a rejected result carrying
:data:`REJECT_UNSUPPORTED_METHOD` instead of silently dispatching to some other
implementation.

Nothing here touches the legacy AngleDrop conic machinery, the Halir-Flusser
direct ellipse fit, or an ``abs(tr)`` fold.  The tangent comes from the circle
crossing and the angle is never folded into ``(0, 90)``, so hydrophobic drops
(``theta > 90``) survive unchanged.

The module is deliberately standalone and pure ``numpy``: it has no image-frame
or OpenCV dependency and no black-box entry point, so the geometry can be
exercised directly on a two-column array.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .fitting import angle_from_tangent, circle_contact, fit_circle

__all__ = [
    "SideFit",
    "ContactAngleResult",
    "measure_side",
    "measure_contact",
    "SUPPORTED_METHODS",
    "NOT_ADOPTED_METHODS",
    "REJECT_TOO_FEW_POINTS",
    "REJECT_BAD_PROFILE",
    "REJECT_DEGENERATE_PROFILE",
    "REJECT_BASELINE",
    "REJECT_NON_CONVERGENT",
    "REJECT_POOR_FIT",
    "REJECT_ONE_SIDED",
    "REJECT_UNSUPPORTED_METHOD",
    "MIN_POINTS",
    "MAX_RMS_FRAC",
]

# --------------------------------------------------------------- error codes
#: Hard, machine-readable refusals.  Every code carries the ``REJECT_`` prefix:
#: a downstream consumer that branches on that prefix must be able to treat the
#: result as unusable, so no soft warning may borrow the prefix.
REJECT_TOO_FEW_POINTS = "REJECT_TOO_FEW_POINTS"
REJECT_BAD_PROFILE = "REJECT_BAD_PROFILE"
REJECT_DEGENERATE_PROFILE = "REJECT_DEGENERATE_PROFILE"
REJECT_BASELINE = "REJECT_BASELINE"
REJECT_NON_CONVERGENT = "REJECT_NON_CONVERGENT"
REJECT_POOR_FIT = "REJECT_POOR_FIT"
REJECT_ONE_SIDED = "REJECT_ONE_SIDED"
#: Recognised but not adopted in this module (``line``/``poly``/``ellipse``).
REJECT_UNSUPPORTED_METHOD = "REJECT_UNSUPPORTED_METHOD"

#: Methods this module actually computes.
SUPPORTED_METHODS = ("circle",)
#: Methods that are named in the wider design but have no adopted
#: implementation *here*.  They are refused, never silently re-routed.
NOT_ADOPTED_METHODS = ("line", "poly", "polynomial", "ellipse")
#: Aliases that resolve onto a supported method.
_METHOD_ALIASES = {"auto": "circle"}

# ------------------------------------------------------------------ thresholds
#: Minimum number of points for a circle fit (``fit_circle`` needs four).
MIN_POINTS = 4
#: Gate on the geometric residual, expressed as a fraction of the characterising
#: scale.  2% is a fitting-quality gate, not an accuracy claim: a real
#: photograph also has to get through segmentation before this is reached.
MAX_RMS_FRAC = 0.02
#: How close the profile must come to the substrate plane, as a fraction of its
#: vertical extent, before the baseline is accepted as "the profile reaches
#: z = 0".  Deliberately relative to the *vertical* span, since a baseline error
#: is vertical.
BASELINE_TOL_FRAC = 0.05
#: Tolerance, as a fraction of the profile span, for a point to count as being
#: on the requested side of the axis.
SIDE_TOL_FRAC = 0.05
#: How far outside the profile's radial range the intersection may fall before
#: the contact point is called an extrapolation rather than a contact.
CONTACT_MARGIN_FRAC = 0.05
#: The fitted radius may exceed the profile span by at most this factor.  Beyond
#: it the arc is effectively a straight line and the curvature -- hence the
#: contact-angle correction the circle method exists to apply -- is not
#: determined by the data.  The bound is loose on purpose: a clean spherical cap
#: at theta = 5 deg already reaches R/span ~ 11.5, so only a near-line is caught.
MAX_RADIUS_SPAN_RATIO = 100.0


@dataclass(frozen=True)
class SideFit:
    """Result of fitting one meridian branch.

    ``angle_deg`` is the contact angle measured *through the liquid* and always
    lies in ``(0, 180)``.  ``contact_rz`` is ``(r, z)`` in the input frame, so
    its second component equals the ``baseline_z`` the profile was referenced
    against.  ``rms_px`` is the circle residual in the profile's own length
    unit (pixels for an image-derived profile).  ``error_code`` is one of the
    ``REJECT_`` constants when ``ok`` is false.
    """

    ok: bool = False
    method: str = "circle"
    angle_deg: float | None = None
    rms_px: float | None = None
    contact_rz: tuple[float, float] | None = None
    #: This baseline-frame module does not know the source image transform;
    #: an image adapter must populate ``contact_xy``.
    contact_xy: tuple[float, float] | None = None
    #: Circle parameters retained for a truthful overlay and exported provenance.
    circle_center_rz: tuple[float, float] | None = None
    circle_radius_px: float | None = None
    n_points: int = 0
    error_code: str | None = None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        def f(v, n=4):
            return None if v is None else round(float(v), n)

        return {
            "ok": bool(self.ok),
            "method": self.method,
            "angle_deg": f(self.angle_deg, 4),
            "rms_px": f(self.rms_px, 4),
            "contact_rz": (
                None
                if self.contact_rz is None
                else [f(self.contact_rz[0], 4), f(self.contact_rz[1], 4)]
            ),
            "contact_xy": (
                None
                if self.contact_xy is None
                else [f(self.contact_xy[0], 4), f(self.contact_xy[1], 4)]
            ),
            "circle_center_rz": (
                None
                if self.circle_center_rz is None
                else [f(self.circle_center_rz[0], 4), f(self.circle_center_rz[1], 4)]
            ),
            "circle_radius_px": f(self.circle_radius_px, 4),
            "n_points": int(self.n_points),
            "error_code": self.error_code,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ContactAngleResult:
    """Result of combining both meridian branches.

    ``angle_deg`` is the mean of the two side angles and is only populated when
    *both* sides are valid; the module never averages one good side with a
    failed one.  ``left``/``right`` keep the per-side :class:`SideFit`, so the
    asymmetry stays visible.  ``contact_rz`` and ``contact_xy`` are the pair
    of per-side contact points, ``((r_left, z), (r_right, z))``.  This module
    is defined on the ``(r, z)`` frame, so an image-frame adapter may replace
    ``contact_xy`` with pixel coordinates.
    """

    ok: bool = False
    method: str = "circle"
    left: SideFit | None = None
    right: SideFit | None = None
    angle_deg: float | None = None
    rms_px: float | None = None
    n_points: int = 0
    contact_xy: tuple | None = None
    contact_rz: tuple | None = None
    baseline: float = 0.0
    asymmetry_deg: float | None = None
    error_code: str | None = None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        def f(v, n=4):
            return None if v is None else round(float(v), n)

        def point(p):
            return None if p is None else [f(p[0], 4), f(p[1], 4)]

        return {
            "ok": bool(self.ok),
            "method": self.method,
            "left": None if self.left is None else self.left.to_dict(),
            "right": None if self.right is None else self.right.to_dict(),
            "angle_deg": f(self.angle_deg, 4),
            "rms_px": f(self.rms_px, 4),
            "n_points": int(self.n_points),
            "contact_xy": (
                None
                if self.contact_xy is None
                else [None if p is None else [f(p[0], 4), f(p[1], 4)] for p in self.contact_xy]
            ),
            "contact_rz": (
                None
                if self.contact_rz is None
                else [point(self.contact_rz[0]), point(self.contact_rz[1])]
            ),
            "baseline": f(self.baseline, 6),
            "asymmetry_deg": f(self.asymmetry_deg, 4),
            "error_code": self.error_code,
            "warnings": list(self.warnings),
        }


# --------------------------------------------------------------- method gate
def _resolve_method(method: str) -> tuple[str | None, str | None]:
    """Map a requested method onto one that is actually implemented.

    Returns ``(resolved, None)`` on success and ``(None, reason)`` otherwise.
    ``'auto'`` collapses onto ``'circle'``; everything else that is not
    ``'circle'`` is refused with a stated reason instead of being quietly sent
    somewhere else.
    """
    name = str(method).strip().lower()
    if name in _METHOD_ALIASES:
        resolved = _METHOD_ALIASES[name]
        if resolved in SUPPORTED_METHODS:
            return resolved, None
    if name in SUPPORTED_METHODS:
        return name, None
    if name in NOT_ADOPTED_METHODS:
        return None, (
            f"method {name!r} is recognised but not adopted in this "
            f"module; only {SUPPORTED_METHODS} is implemented, and it "
            f"is not silently substituted"
        )
    return None, (
        f"unknown method {name!r}; supported: {SUPPORTED_METHODS} (plus {sorted(_METHOD_ALIASES)})"
    )


# --------------------------------------------------------------- input helpers
def _coerce_rz(profile) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(r, z)`` from an ``(N, 2)`` or ``(2, N)`` array, else ``None``."""
    try:
        arr = np.asarray(profile, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2:
        return None
    if arr.shape[1] == 2:
        return arr[:, 0].copy(), arr[:, 1].copy()
    if arr.shape[0] == 2:
        return arr[0].copy(), arr[1].copy()
    return None


def _is_missing(profile) -> bool:
    if profile is None:
        return True
    try:
        return np.asarray(profile).size == 0
    except (TypeError, ValueError):
        return False


def _bad(
    *, side: str, method: str, n_points: int, code: str, message: str, notes: tuple[str, ...] = ()
) -> SideFit:
    return SideFit(
        ok=False,
        method=method,
        n_points=n_points,
        error_code=code,
        warnings=tuple(notes) + (f"{side}: {message}",),
    )


# ------------------------------------------------------------------ side fit
def measure_side(
    profile_rz,
    side,
    method: str = "circle",
    *,
    baseline_z: float = 0.0,
    rms_frac_max: float = MAX_RMS_FRAC,
    baseline_tol_frac: float = BASELINE_TOL_FRAC,
    baseline_reference_span_z: float | None = None,
    baseline_reference_span: float | None = None,
) -> SideFit:
    """Measure the contact angle of one meridian branch.

    ``profile_rz`` is an ``(N, 2)`` array of ``(r, z)`` samples (a ``(2, N)``
    array is also accepted) taken from the apex to the contact point of a single
    branch.  ``side`` must be exactly ``'left'`` or ``'right'``; the left branch
    must have ``r <= 0`` and the right ``r >= 0``.  ``baseline_z`` is the
    ``z`` of the substrate plane in the supplied coordinates, so the substrate is
    at ``z - baseline_z = 0``. Optional ``baseline_reference_span_z`` and
    ``baseline_reference_span`` let callers fit a local arc while keeping baseline
    tolerances relative to the full, independently observed drop contour.

    Only ``method='circle'`` is computed; ``'auto'`` is an alias for it.  Any
    other recognised method yields a result with
    :data:`REJECT_UNSUPPORTED_METHOD` rather than a silently different answer.
    A wrong ``side`` string raises :class:`ValueError`, because that is a caller
    error, not a property of the data.
    """
    side = str(side)
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")

    raw_method = str(method).strip().lower()
    resolved, why = _resolve_method(raw_method)
    rz = _coerce_rz(profile_rz)
    n_points = 0 if rz is None else int(rz[0].size)

    if resolved is None:
        return SideFit(
            ok=False,
            method=raw_method,
            n_points=n_points,
            error_code=REJECT_UNSUPPORTED_METHOD,
            warnings=(why,),
        )

    notes: list[str] = []
    if raw_method == "auto":
        notes.append("method='auto' resolved to 'circle'")

    if rz is None:
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_BAD_PROFILE,
            message="profile must be an (N, 2) array of (r, z) samples",
            notes=tuple(notes),
        )

    r, z = rz
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(z))):
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_BAD_PROFILE,
            message="profile contains non-finite values",
            notes=tuple(notes),
        )

    if n_points < MIN_POINTS:
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_TOO_FEW_POINTS,
            message=f"need at least {MIN_POINTS} points, got {n_points}",
            notes=tuple(notes),
        )

    z_rel = z - float(baseline_z)
    span_r = float(np.ptp(r))
    span_z = float(np.ptp(z_rel))
    span = max(span_r, span_z)
    if span_r <= 0.0 or span_z <= 0.0 or span < 1e-12:
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_DEGENERATE_PROFILE,
            message=(
                f"profile has no extent (radial span {span_r:g}, "
                f"vertical span {span_z:g}); not a drop branch"
            ),
            notes=tuple(notes),
        )

    # The side tolerance is a fraction of the *radial* span, so a mirrored
    # branch is always caught: its extreme radial value equals the full span,
    # which can never sit inside a small fraction of it.
    side_tol = SIDE_TOL_FRAC * span_r
    if side == "left" and float(np.max(r)) > side_tol:
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_BAD_PROFILE,
            message=(
                f"left profile must have r <= 0 in this frame, but "
                f"max(r) = {float(np.max(r)):.4g}; a magnitude-only "
                f"profile must be negated before calling"
            ),
            notes=tuple(notes),
        )
    if side == "right" and float(np.min(r)) < -side_tol:
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_BAD_PROFILE,
            message=(
                f"right profile must have r >= 0 in this frame, but min(r) = {float(np.min(r)):.4g}"
            ),
            notes=tuple(notes),
        )

    baseline_height = span_z
    baseline_extent = span
    for name, value in (
        ("baseline_reference_span_z", baseline_reference_span_z),
        ("baseline_reference_span", baseline_reference_span),
    ):
        if value is None:
            continue
        try:
            reference = float(value)
        except (TypeError, ValueError):
            reference = float("nan")
        if not math.isfinite(reference) or reference <= 0.0:
            return _bad(
                side=side,
                method=resolved,
                n_points=n_points,
                code=REJECT_BAD_PROFILE,
                message=f"{name} must be a finite positive number",
                notes=tuple(notes),
            )
        if name == "baseline_reference_span_z":
            baseline_height = max(baseline_height, reference)
            baseline_extent = max(baseline_extent, reference)
        else:
            baseline_extent = max(baseline_extent, reference)

    # The substrate plane is z = 0 in this frame.  A usable branch must both
    # *reach* it and not *cross below* it: a profile that ends well above z = 0
    # never touched the substrate, and one that descends well below it means the
    # claimed baseline is in the wrong place (or there is liquid under the
    # substrate).  Both are baseline placement errors, not fit errors.
    reach = float(np.min(np.abs(z_rel)))
    if reach > baseline_tol_frac * baseline_height:
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_BASELINE,
            message=(
                f"profile does not reach the substrate plane "
                f"(closest approach {reach:.4g} px, tolerance "
                f"{baseline_tol_frac * baseline_height:.4g} px at "
                f"baseline_z={float(baseline_z):g})"
            ),
            notes=tuple(notes),
        )
    if float(np.min(z_rel)) < -baseline_tol_frac * baseline_extent:
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_BASELINE,
            message=(
                f"profile descends {abs(float(np.min(z_rel))):.4g} px "
                f"below the substrate plane at "
                f"baseline_z={float(baseline_z):g}; the baseline is "
                f"misplaced"
            ),
            notes=tuple(notes),
        )

    fit = fit_circle(r, z_rel)
    if fit is None:
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_NON_CONVERGENT,
            message="circle fit did not converge",
            notes=tuple(notes),
        )
    rc, zc, radius, rms = (float(v) for v in fit)
    if (
        not (
            math.isfinite(rc) and math.isfinite(zc) and math.isfinite(radius) and math.isfinite(rms)
        )
        or radius <= 0.0
    ):
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_NON_CONVERGENT,
            message="circle fit returned non-finite parameters",
            notes=tuple(notes),
        )

    scale = max(radius, span)
    if radius > MAX_RADIUS_SPAN_RATIO * span:
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_DEGENERATE_PROFILE,
            message=(
                f"fitted radius {radius:.4g} is "
                f"{radius / span:.4g}x the profile span; a "
                f"line-like arc does not determine a curvature"
            ),
            notes=tuple(notes),
        )
    if rms > rms_frac_max * scale:
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_POOR_FIT,
            message=(
                f"circle residual RMS {rms:.4g} px exceeds "
                f"{rms_frac_max:.3g} x scale {scale:.4g} px"
            ),
            notes=tuple(notes),
        )

    # Contact point: where the fitted circle crosses the substrate plane.  The
    # crossing nearest the profile's own lowest sample is chosen so the correct
    # root is picked even when the circle centre is far off the axis.  The angle
    # is then taken from the circle tangent through the shared angle convention,
    # so the left/right sign and the (0, 180) range live in exactly one place.
    i_low = int(np.argmin(np.abs(z_rel)))
    _, r0 = circle_contact(rc, zc, radius, side, near_r=float(r[i_low]))
    if r0 is None:
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_BASELINE,
            message=(
                f"fitted circle (centre r={rc:.4g}, z={zc:.4g}, "
                f"R={radius:.4g}) never reaches z="
                f"{float(baseline_z):g}"
            ),
            notes=tuple(notes),
        )
    r0 = float(r0)

    # perpendicular to the radius vector (r0 - rc, -zc), oriented upwards
    angle = angle_from_tangent(zc, r0 - rc, side)
    if angle is None:
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_BAD_PROFILE,
            message="tangent at the contact point could not be oriented",
            notes=tuple(notes),
        )
    angle = float(angle)
    if not (0.0 < angle < 180.0):
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_BAD_PROFILE,
            message=f"contact angle {angle!r} left the interval (0, 180)",
            notes=tuple(notes),
        )

    if (side == "left" and r0 > side_tol) or (side == "right" and r0 < -side_tol):
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_BAD_PROFILE,
            message=f"contact point r={r0:.4g} fell on the wrong side of the axis",
            notes=tuple(notes),
        )

    margin = CONTACT_MARGIN_FRAC * span
    if r0 < float(np.min(r)) - margin or r0 > float(np.max(r)) + margin:
        return _bad(
            side=side,
            method=resolved,
            n_points=n_points,
            code=REJECT_BAD_PROFILE,
            message=(
                f"contact point r={r0:.4g} lies outside the profile "
                f"radial range [{float(np.min(r)):.4g}, "
                f"{float(np.max(r)):.4g}]"
            ),
            notes=tuple(notes),
        )

    return SideFit(
        ok=True,
        method=resolved,
        angle_deg=angle,
        rms_px=rms,
        contact_rz=(float(r0), float(baseline_z)),
        contact_xy=None,
        circle_center_rz=(rc, zc),
        circle_radius_px=radius,
        n_points=n_points,
        error_code=None,
        warnings=tuple(notes),
    )


# --------------------------------------------------------------- both sides
def measure_contact(
    profile_left,
    profile_right,
    baseline_z: float = 0.0,
    *,
    method: str = "circle",
    rms_frac_max: float = MAX_RMS_FRAC,
    baseline_tol_frac: float = BASELINE_TOL_FRAC,
    baseline_reference_span_z: float | None = None,
    baseline_reference_span: float | None = None,
) -> ContactAngleResult:
    """Combine both meridian branches into one static contact angle.

    Both branches are mandatory.  A missing or empty branch is refused with
    :data:`REJECT_ONE_SIDED`; the module never reports a one-sided angle as if
    it were the answer.  The reported ``angle_deg`` is the unweighted mean of the
    two side angles, so a hydrophobic drop keeps its ``> 90`` value on each side
    and in the mean.
    """
    raw_method = str(method).strip().lower()
    resolved, _ = _resolve_method(raw_method)
    result_method = resolved if resolved is not None else raw_method

    def one(profile, side: str) -> SideFit:
        if _is_missing(profile):
            return SideFit(
                ok=False,
                method=result_method,
                n_points=0,
                error_code=REJECT_ONE_SIDED,
                warnings=(
                    f"{side}: profile is empty or missing; a one-sided angle is not reported",
                ),
            )
        return measure_side(
            profile,
            side,
            method=method,
            baseline_z=baseline_z,
            rms_frac_max=rms_frac_max,
            baseline_tol_frac=baseline_tol_frac,
            baseline_reference_span_z=baseline_reference_span_z,
            baseline_reference_span=baseline_reference_span,
        )

    left = one(profile_left, "left")
    right = one(profile_right, "right")

    notes = [f"left: {w}" for w in left.warnings] + [f"right: {w}" for w in right.warnings]

    if left.ok and right.ok:
        angle = 0.5 * (float(left.angle_deg) + float(right.angle_deg))
        return ContactAngleResult(
            ok=True,
            method=result_method,
            left=left,
            right=right,
            angle_deg=angle,
            rms_px=max(float(left.rms_px), float(right.rms_px)),
            n_points=int(left.n_points + right.n_points),
            contact_xy=None,
            contact_rz=(left.contact_rz, right.contact_rz),
            baseline=float(baseline_z),
            asymmetry_deg=abs(float(left.angle_deg) - float(right.angle_deg)),
            error_code=None,
            warnings=tuple(notes),
        )

    codes = [c for c in (left.error_code, right.error_code) if c]
    if REJECT_ONE_SIDED in codes:
        code = REJECT_ONE_SIDED
    elif codes:
        code = codes[0]
    else:
        code = REJECT_BAD_PROFILE

    return ContactAngleResult(
        ok=False,
        method=result_method,
        left=left,
        right=right,
        angle_deg=None,
        rms_px=None,
        n_points=int(left.n_points + right.n_points),
        contact_xy=None,
        contact_rz=None,
        baseline=float(baseline_z),
        asymmetry_deg=None,
        error_code=code,
        warnings=tuple(notes),
    )
