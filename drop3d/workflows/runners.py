"""Concrete runners for the two measurement workflows.

This module is the *seam* layer.  It does not segment, fit or invent physics:
it wires the five fixed stages of :mod:`drop3d.workflows.stages` to the
numerics that already exist in this package, so a single sample can be run
end-to-end and its result serialised.  The two public runners are

``run_contact_angle(record, points, method='circle')``
    A static sessile contact angle from an explicit ``(N, 2)`` meridian
    contour.  The contour is adapted through
    :mod:`drop3d.workflows.contours` (``to_baseline_rz`` ->
    ``meridian_branches``) and measured with the single adopted method,
    :func:`drop3d.contact_angle.measure_contact`.

``run_interfacial_tension(record, profile, bond_bounds=...)``
    A pendant-drop surface tension.  The profile stays in the ``(2, N)``
    ``image_px`` layout :func:`drop3d.tensiometry.young_laplace_fit` requires;
    it is deliberately *not* converted to ``(r, z)``.

``run_fixture(fixture)``
    A single self-checking synthetic trial: dispatch to the runner the
    :class:`drop3d.workflows.fixtures.Fixture` was built for, and attach the
    fixture's ``expected`` values and notes to the run.

Every stage produces an outcome.  A stage that cannot run records
``not_ready`` (missing input or metadata) or ``unsupported`` (a method this
build does not implement); only an unexpected exception becomes ``failed``.
Downstream stages are recorded as ``skipped`` so the report always has the same
five rows.

What this module is not
-----------------------
It does not import real data, train anything, run reinforcement learning,
enhance images, or add a new fitting algorithm.  A real photograph belongs
upstream of the ``contour`` stage: segment it, extract a contour, and hand the
points (or pendant profile) to these runners.  The synthetic fixtures exist to
prove the plumbing, not the accuracy on a camera image, and the runs say so in
their notes.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from drop3d.contact_angle import measure_contact
from drop3d.tensiometry import surface_tension, young_laplace_fit
from drop3d.validity import assess
from drop3d.workflows.contours import (
    Contour,
    ContourError,
    meridian_branches,
    near_contact_band,
    to_baseline_rz,
)
from drop3d.workflows.fixtures import Fixture
from drop3d.workflows.inputs import (
    DEFAULT_GRAVITY_M_S2,
    InputError,
    PhysicalParameters,
)
from drop3d.workflows.manifest import (
    FRAME_BASELINE_RZ,
    FRAME_IMAGE_PX,
    FRAMES,
    METHOD_CONTACT_ANGLE,
    METHOD_INTERFACIAL_TENSION,
    GeometryHints,
    PhysicalMetadata,
    SampleRecord,
)
from drop3d.workflows.qc import (
    DEFAULT_QC_THRESHOLDS,
    VERDICT_REJECT,
    QCReport,
    qc_angle_geometry,
    qc_bond,
    qc_calibration,
    qc_fit,
    qc_gamma,
    qc_validity_report,
)
from drop3d.workflows.results import (
    STATUS_OK,
    SampleResult,
    WorkflowRun,
    check_serialisable,
    to_jsonable,
    utc_now_iso,
    verdict_to_status,
    worst_status,
)
from drop3d.workflows.stages import (
    STAGE_CONTOUR,
    STAGE_FIT,
    STAGE_INPUT,
    STAGE_QC,
    STAGE_SERIALISE,
    StageBlocked,
    StageCollector,
)

__all__ = [
    "DEFAULT_BAND_FRAC",
    "run_contact_angle",
    "run_fixture",
    "run_interfacial_tension",
]

#: Fraction of the drop height used for the near-contact band when the record
#: does not declare one.  Mirrors the fixture default and the ``band_frac``
#: geometry hint; it only feeds QC diagnostics, never the fitted angle.
DEFAULT_BAND_FRAC = 0.05

#: Contact-angle methods this runner actually wires up.  ``measure_contact``
#: supports ``circle`` and treats ``auto`` as its alias; everything else is
#: refused with ``unsupported`` rather than silently re-routed.
_CONTACT_ANGLE_METHODS = ("circle", "auto")

#: Minimum points per meridian branch for a tangent: ``measure_side`` needs four.
_MIN_BRANCH_POINTS = 4

#: Minimum profile points for :func:`young_laplace_fit` (it refuses fewer than 10).
_MIN_PROFILE_POINTS = 10

_CONTACT_ANGLE_NOTE = (
    "contact angle from an explicit (N, 2) meridian contour. A real photograph "
    "must be segmented upstream and enter through the contour stage. The angle "
    "is a static/geometric angle, not an advancing or receding angle."
)
_TENSION_NOTE = (
    "interfacial tension from a (2, N) image_px pendant profile via the "
    "Young-Laplace fit. A real photograph must be segmented upstream and enter "
    "through the contour stage; the profile is never converted to (r, z) here."
)
_FIXTURE_NOTE = (
    "synthetic plumbing trial: a passing run validates the stage seams, units "
    "and serialisation, not accuracy on a real photograph."
)


# ------------------------------------------------------------------ plumbing
@dataclass(frozen=True)
class MeasurementSample(SampleResult):
    """A :class:`SampleResult` that also carries the published measurement fields.

    ``SampleResult.payload`` is empty by design; this subclass returns the
    measured values (angle, gamma, ...) so they appear at the top level of the
    serialised sample instead of being buried in the diagnostics.  Everything
    that failed QC is stored as ``None``, never as a usable number.
    """

    measured: Mapping[str, Any] = field(default_factory=dict)

    def payload(self) -> dict:
        return dict(self.measured)


@dataclass
class _StageResult:
    """What one stage hands to the next: a payload plus its provenance.

    ``StageCollector`` reads ``diagnostics`` and ``warnings`` off whatever a
    stage returns, so this keeps the value and the record of it in one object.
    Diagnostics are made JSON-safe here (non-finite floats become ``None``) so a
    non-converged fit's infinite residual cannot poison the run report.
    """

    payload: Any
    diagnostics: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.diagnostics = _finite_deep(self.diagnostics)


def _frame_of(record: SampleRecord) -> str:
    """The record's declared frame, defaulting to ``image_px`` when unstated."""
    frame = record.geometry.frame
    return FRAME_IMAGE_PX if frame is None else frame


def _run_pipeline(stages: Sequence[tuple[str, Callable[[], Any]]]) -> StageCollector:
    """Run the fixed stage list, recording ``skipped`` for anything not reached.

    A stage that returns ``None`` is treated as blocked (``StageCollector``
    returns ``None`` for ``not_ready``/``unsupported``/``failed``); every later
    stage is still recorded, so the report always has the full five rows.
    """
    collector = StageCollector()
    blocked = False
    for name, fn in stages:
        if blocked:
            collector.skip(name, "not attempted: an earlier stage produced no value")
            continue
        if collector.run(name, fn) is None:
            blocked = True
    return collector


def _sample_status(stages: Sequence[Any], qc: QCReport | None) -> str:
    """The sample's status: the worst stage, downgraded further by a QC reject."""
    status = worst_status(o.status for o in stages)
    if status != STATUS_OK:
        return status
    if qc is not None:
        return verdict_to_status(qc.verdict)
    return STATUS_OK


def _combine_qc(reports: Sequence[QCReport]) -> QCReport:
    """Concatenate QC reports and drop non-finite values so the run serialises.

    The verdict is already stored per item, so replacing an ``inf`` residual
    with ``None`` for transport cannot change a decision; it only stops a
    non-converged fit's infinite RMS from making a report file unparseable.
    """
    items = []
    for report in reports:
        for item in report.items:
            items.append(
                replace(
                    item, value=_finite_deep(item.value), threshold=_finite_deep(item.threshold)
                )
            )
    return QCReport.from_items(items, provenance="drop3d.workflows.runners")


def _finite_deep(value: Any) -> Any:
    """Replace non-finite floats (at any depth) with ``None``."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _finite_deep(value.item())
    if isinstance(value, Mapping):
        return {k: _finite_deep(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_deep(v) for v in value]
    return value


def _check_value(report: Any, name: str) -> float | None:
    """The value of a named check in a :class:`drop3d.validity.ValidityReport`."""
    if report is None:
        return None
    for check in getattr(report, "checks", ()) or ():
        if getattr(check, "name", None) == name:
            value = getattr(check, "value", None)
            return None if value is None else float(value)
    return None


def _fit_diagnostics(fit: Any) -> dict:
    """A JSON-safe view of a fit result for a run's diagnostics."""
    if fit is None or not hasattr(fit, "to_dict"):
        return {}
    return to_jsonable(fit.to_dict())


# --------------------------------------------------------------- contact angle
def run_contact_angle(
    record: SampleRecord,
    points: Any,
    *,
    method: str = "circle",
    band_frac: float | None = None,
    baseline_reference_span_z: float | None = None,
    baseline_reference_span: float | None = None,
    thresholds: Any = DEFAULT_QC_THRESHOLDS,
) -> WorkflowRun:
    """Measure a static contact angle from an explicit ``(N, 2)`` contour.

    ``points`` are in the record's declared frame (``record.geometry.frame``,
    defaulting to ``image_px``).  The contour is converted to the baseline
    ``(r, z)`` frame with the record's ``baseline``/``axis`` hints, split into
    meridian branches, and passed to :func:`drop3d.contact_angle.measure_contact`.

    If local angle fitting uses only a lower contour window, provide the full
    contour's ``baseline_reference_span_z`` and ``baseline_reference_span`` so
    pixel-level baseline offsets are judged against the complete drop geometry.

    The returned :class:`~drop3d.workflows.results.WorkflowRun` always carries
    all five stages.  When QC rejects the geometry the run status is ``invalid``
    and the published angle is ``None``; the fit itself and the rejection reason
    stay in the diagnostics.
    """
    started_at = utc_now_iso()
    t0 = time.perf_counter()
    ctx: dict[str, Any] = {}
    source = record.sample_id
    method_norm = str(method).strip().lower()
    frame = _frame_of(record)

    def common() -> dict:
        return {"frame": frame, "method": method_norm, "source": source}

    def stage_input() -> _StageResult:
        if points is None:
            raise StageBlocked("not_ready", "no contour points were supplied", diagnostics=common())
        try:
            arr = np.asarray(points, dtype=float)
        except (TypeError, ValueError) as exc:
            raise StageBlocked(
                "not_ready", f"contour points are not numeric: {exc}", diagnostics=common()
            ) from exc
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise StageBlocked(
                "not_ready",
                f"contour points must have shape (N, 2), got {arr.shape}",
                diagnostics=common(),
            )
        if arr.shape[0] < _MIN_BRANCH_POINTS:
            raise StageBlocked(
                "not_ready",
                f"a contour needs at least {_MIN_BRANCH_POINTS} points, got {arr.shape[0]}",
                diagnostics=common(),
            )
        if not np.all(np.isfinite(arr)):
            raise StageBlocked(
                "not_ready", "the contour contains non-finite coordinates", diagnostics=common()
            )
        if method_norm not in _CONTACT_ANGLE_METHODS:
            raise StageBlocked(
                "unsupported",
                f"contact-angle method {method!r} is not implemented in this build; "
                f"supported methods are {list(_CONTACT_ANGLE_METHODS)}",
                diagnostics=common(),
            )
        if frame not in FRAMES:
            raise StageBlocked(
                "not_ready",
                f"unknown contour frame {frame!r}; known frames are {list(FRAMES)}",
                diagnostics=common(),
            )
        geometry = record.geometry
        baseline = 0.0 if geometry.baseline is None else float(geometry.baseline)
        axis = 0.0 if geometry.axis is None else float(geometry.axis)
        if frame == FRAME_IMAGE_PX and (geometry.baseline is None or geometry.axis is None):
            raise StageBlocked(
                "not_ready",
                "an image_px contour needs geometry.baseline and geometry.axis to be "
                "converted to the baseline (r, z) frame; these are hints, and a wrong "
                "one is a wrong angle, so a missing one is refused",
                diagnostics=common(),
            )
        effective_band = (
            float(band_frac)
            if band_frac is not None
            else (
                float(geometry.band_frac) if geometry.band_frac is not None else DEFAULT_BAND_FRAC
            )
        )
        payload = {
            "points": arr,
            "frame": frame,
            "baseline": baseline,
            "axis": axis,
            "band_frac": effective_band,
        }
        ctx["input"] = payload
        diagnostics = dict(common())
        diagnostics.update(
            {
                "n_points": int(arr.shape[0]),
                "baseline": baseline,
                "axis": axis,
                "band_frac": effective_band,
                "baseline_reference_span_z": baseline_reference_span_z,
                "baseline_reference_span": baseline_reference_span,
                "record_method": record.method,
            }
        )
        return _StageResult(payload=payload, diagnostics=diagnostics)

    def stage_contour() -> _StageResult:
        inp = ctx["input"]
        contour = Contour(
            points=inp["points"],
            frame=inp["frame"],
            source=source,
            meta={"sample_id": source, "record_method": record.method},
        )
        # Explicit frame conversion for the diagnostic; meridian_branches applies
        # the identical transform internally.
        rz = to_baseline_rz(contour, baseline=inp["baseline"], axis=inp["axis"])
        try:
            branches = meridian_branches(contour, baseline=inp["baseline"], axis=inp["axis"])
        except ContourError as exc:
            raise StageBlocked(
                "not_ready",
                f"the contour could not be split into meridian branches: {exc}",
                diagnostics=common(),
            ) from exc
        if branches.n_left < _MIN_BRANCH_POINTS or branches.n_right < _MIN_BRANCH_POINTS:
            raise StageBlocked(
                "not_ready",
                f"both meridian branches are required, got {branches.n_left} left and "
                f"{branches.n_right} right points (minimum {_MIN_BRANCH_POINTS}); a "
                f"one-sided angle is never reported",
                diagnostics={**common(), "n_left": branches.n_left, "n_right": branches.n_right},
            )
        band_info: dict[str, dict] = {}
        for side, branch in (("left", branches.left), ("right", branches.right)):
            try:
                _, info = near_contact_band(
                    branch, band_frac=inp["band_frac"], contact_z=0.0, min_points=_MIN_BRANCH_POINTS
                )
            except ContourError as exc:
                info = {
                    "band_frac": inp["band_frac"],
                    "n_branch": int(branch.shape[0]),
                    "n_band": 0,
                    "monotone": False,
                    "error": str(exc),
                }
            band_info[side] = info
        reversals = {"left": int(branches.reversals_left), "right": int(branches.reversals_right)}
        payload = {"branches": branches, "band_info": band_info, "reversals": reversals}
        ctx["contour"] = payload
        diagnostics = dict(common())
        diagnostics.update(
            {
                "n_left": branches.n_left,
                "n_right": branches.n_right,
                "n_dropped_near_axis": branches.dropped_near_axis,
                "rz_span": [float(v) for v in np.ptp(rz, axis=0)],
                "reversals": reversals,
                "band_frac": inp["band_frac"],
                "band_points": {k: v.get("n_band") for k, v in band_info.items()},
            }
        )
        return _StageResult(payload=payload, diagnostics=diagnostics)

    def stage_fit() -> _StageResult:
        branches = ctx["contour"]["branches"]
        result = measure_contact(
            branches.left,
            branches.right,
            baseline_z=0.0,
            method=method_norm,
            baseline_reference_span_z=baseline_reference_span_z,
            baseline_reference_span=baseline_reference_span,
        )
        ctx["fit"] = result
        diagnostics = dict(common())
        diagnostics.update(
            {
                "fit": "drop3d.contact_angle.measure_contact",
                "ok": bool(result.ok),
                "angle_deg": result.angle_deg,
                "error_code": result.error_code,
                "rms_px": result.rms_px,
                "n_points": result.n_points,
                "left_angle_deg": None if result.left is None else result.left.angle_deg,
                "right_angle_deg": None if result.right is None else result.right.angle_deg,
                "asymmetry_deg": result.asymmetry_deg,
            }
        )
        return _StageResult(payload=result, diagnostics=diagnostics)

    def stage_qc() -> _StageResult:
        result = ctx["fit"]
        band_info = ctx["contour"]["band_info"]
        reversals = ctx["contour"]["reversals"]
        left = None if result.left is None else result.left.angle_deg
        right = None if result.right is None else result.right.angle_deg
        report = qc_angle_geometry(
            left, right, band_info=band_info, reversals=reversals, thresholds=thresholds
        )
        ctx["qc"] = report
        diagnostics = dict(common())
        diagnostics.update(
            {
                "qc": "drop3d.workflows.qc.qc_angle_geometry",
                "verdict": report.verdict,
                "n_items": len(report.items),
                "rejected": [i.name for i in report.rejected()],
                "warnings": [i.name for i in report.warnings()],
            }
        )
        return _StageResult(payload=report, diagnostics=diagnostics)

    def stage_serialise() -> _StageResult:
        result = ctx["fit"]
        report = ctx["qc"]
        published = report.verdict != VERDICT_REJECT

        def side_angle(name: str) -> float | None:
            fit = getattr(result, name, None)
            return None if fit is None or fit.angle_deg is None else float(fit.angle_deg)

        sample_payload = {
            "theta_deg": (
                float(result.angle_deg) if published and result.angle_deg is not None else None
            ),
            "theta_left_deg": side_angle("left") if published else None,
            "theta_right_deg": side_angle("right") if published else None,
            "asymmetry_deg": (
                float(result.asymmetry_deg)
                if published and result.asymmetry_deg is not None
                else None
            ),
            "published": published,
        }
        sample_diagnostics = dict(common())
        sample_diagnostics.update(
            {
                "fit": _fit_diagnostics(result),
                "branches": ctx["contour"]["branches"].to_dict(),
                "band_info": to_jsonable(ctx["contour"]["band_info"]),
                "reversals": ctx["contour"]["reversals"],
                "qc": report.to_dict(),
            }
        )
        check_serialisable(
            {"payload": sample_payload, "diagnostics": sample_diagnostics, "qc": report.to_dict()}
        )
        ctx["serialise"] = {"payload": sample_payload, "diagnostics": sample_diagnostics}
        diagnostics = dict(common())
        diagnostics.update({"json_ok": True, "published": published})
        return _StageResult(
            payload={"payload": sample_payload, "diagnostics": sample_diagnostics},
            diagnostics=diagnostics,
        )

    stages = (
        (STAGE_INPUT, stage_input),
        (STAGE_CONTOUR, stage_contour),
        (STAGE_FIT, stage_fit),
        (STAGE_QC, stage_qc),
        (STAGE_SERIALISE, stage_serialise),
    )
    collector = _run_pipeline(stages)
    stages_tuple = tuple(collector.report.stages)
    qc = ctx.get("qc")
    serialised = ctx.get("serialise", {"payload": {}, "diagnostics": {}})

    sample = MeasurementSample(
        sample_id=record.sample_id,
        group_id=record.group_id,
        method=METHOD_CONTACT_ANGLE,
        status=_sample_status(stages_tuple, qc),
        stages=stages_tuple,
        qc=qc,
        diagnostics=serialised["diagnostics"],
        notes=(_CONTACT_ANGLE_NOTE,),
        warnings=tuple(collector.warnings),
        measured=serialised["payload"],
    )

    run_diagnostics: dict[str, Any] = {
        "frame": ctx.get("input", {}).get("frame", frame),
        "method": method_norm,
        "source": source,
        "fit": _fit_diagnostics(ctx.get("fit")),
        "qc": None if qc is None else qc.to_dict(),
    }
    return WorkflowRun(
        workflow="contact_angle",
        stages=stages_tuple,
        samples=(sample,),
        qc=qc,
        inputs={
            "sample_id": record.sample_id,
            "group_id": record.group_id,
            "record_method": record.method,
            "frame": ctx.get("input", {}).get("frame"),
            "band_frac": ctx.get("input", {}).get("band_frac"),
        },
        provenance={
            "runner": "drop3d.workflows.runners.run_contact_angle",
            "contour": "drop3d.workflows.contours",
            "fit": "drop3d.contact_angle.measure_contact",
            "qc": "drop3d.workflows.qc.qc_angle_geometry",
        },
        diagnostics=run_diagnostics,
        notes=(_CONTACT_ANGLE_NOTE,),
        warnings=tuple(collector.warnings),
        started_at=started_at,
        duration_s=time.perf_counter() - t0,
    )


# ------------------------------------------------------------ interfacial tension
def run_interfacial_tension(
    record: SampleRecord,
    profile: Any,
    *,
    bond_bounds: tuple[float, float] = (1e-3, 20.0),
    thresholds: Any = DEFAULT_QC_THRESHOLDS,
) -> WorkflowRun:
    """Measure a pendant-drop surface tension from a ``(2, N)`` profile.

    ``profile`` must stay in the ``image_px`` ``(2, N)`` layout that
    :func:`drop3d.tensiometry.young_laplace_fit` expects; it is never converted
    to ``(r, z)``.  The record's metadata must supply ``delta_rho_kg_m3`` and
    ``px_size_mm`` (and optionally needle diameter and volume, which unlock the
    volume-binding and Worthington gates).

    The runner composes ``qc_fit``, ``qc_bond``, ``qc_gamma``, ``qc_calibration``
    and ``qc_validity_report``.  A surface tension that fails a hard check is
    not published: the run status becomes ``invalid`` and ``gamma_mN_m`` is
    ``None``, while the fit and the rejection reasons stay in the diagnostics.
    """
    started_at = utc_now_iso()
    t0 = time.perf_counter()
    ctx: dict[str, Any] = {}
    source = record.sample_id
    method_name = "young_laplace_fit"
    frame = _frame_of(record)

    def common() -> dict:
        return {"frame": frame, "method": method_name, "source": source}

    def stage_input() -> _StageResult:
        if profile is None:
            raise StageBlocked("not_ready", "no pendant profile was supplied", diagnostics=common())
        try:
            arr = np.asarray(profile, dtype=float)
        except (TypeError, ValueError) as exc:
            raise StageBlocked(
                "not_ready", f"pendant profile is not numeric: {exc}", diagnostics=common()
            ) from exc
        if arr.ndim != 2 or arr.shape[0] != 2:
            raise StageBlocked(
                "not_ready",
                f"the pendant profile must be a (2, N) array in image_px, got shape "
                f"{arr.shape}; it is not converted between frames here",
                diagnostics=common(),
            )
        if frame == FRAME_BASELINE_RZ:
            raise StageBlocked(
                "not_ready",
                "young_laplace_fit expects the (2, N) image_px profile, but the record "
                "declares the baseline_rz frame; supply the profile in image_px instead "
                "of converting it",
                diagnostics=common(),
            )
        if frame not in FRAMES:
            raise StageBlocked(
                "not_ready",
                f"unknown profile frame {frame!r}; known frames are {list(FRAMES)}",
                diagnostics=common(),
            )
        try:
            params = PhysicalParameters.from_record(record)
        except InputError as exc:
            raise StageBlocked(
                "not_ready", f"the record metadata is contradictory: {exc}", diagnostics=common()
            ) from exc
        missing = params.missing(["delta_rho_kg_m3", "px_size_mm"])
        if missing:
            raise StageBlocked(
                "not_ready",
                f"missing required metadata {missing} (accepted spellings carry their "
                f"unit, e.g. delta_rho_kg_m3/delta_rho_g_cm3 and px_size_mm/px_size_um)",
                diagnostics={**common(), "missing": missing},
            )
        payload = {
            "profile": arr,
            "params": params,
            "frame": frame,
            "gravity_m_s2": float(params.gravity_m_s2 or DEFAULT_GRAVITY_M_S2),
        }
        ctx["input"] = payload
        diagnostics = dict(common())
        diagnostics.update(
            {
                "n_points": int(arr.shape[1]),
                "parameters": params.describe(
                    [
                        "delta_rho_kg_m3",
                        "px_size_mm",
                        "needle_diameter_mm",
                        "volume_m3",
                        "gravity_m_s2",
                    ]
                ),
                "resolved_gravity_m_s2": payload["gravity_m_s2"],
                "record_method": record.method,
            }
        )
        return _StageResult(payload=payload, diagnostics=diagnostics)

    def stage_contour() -> _StageResult:
        arr = ctx["input"]["profile"]
        if arr.shape[1] < _MIN_PROFILE_POINTS:
            raise StageBlocked(
                "not_ready",
                f"the Young-Laplace fit needs at least {_MIN_PROFILE_POINTS} profile "
                f"points, got {arr.shape[1]}",
                diagnostics=common(),
            )
        if not np.all(np.isfinite(arr)):
            raise StageBlocked(
                "not_ready", "the profile contains non-finite coordinates", diagnostics=common()
            )
        span_px = float(np.hypot(np.ptp(arr[0]), np.ptp(arr[1])))
        if not np.isfinite(span_px) or span_px <= 0.0:
            raise StageBlocked("not_ready", "the profile has no extent", diagnostics=common())
        ctx["contour"] = {"profile": arr, "span_px": span_px}
        diagnostics = dict(common())
        diagnostics.update(
            {
                "n_points": int(arr.shape[1]),
                "span_px": span_px,
                "adaptation": "image_px (2, N) kept as fit input",
            }
        )
        return _StageResult(payload={"profile": arr, "span_px": span_px}, diagnostics=diagnostics)

    def stage_fit() -> _StageResult:
        arr = ctx["contour"]["profile"]
        result = young_laplace_fit(arr, bond_bounds=bond_bounds)
        ctx["fit"] = result
        diagnostics = dict(common())
        diagnostics.update(
            {
                "fit": "drop3d.tensiometry.young_laplace_fit",
                "ok": bool(result.ok),
                "bond": result.bond,
                "radius_px": result.radius_px,
                "rms_px": result.rms_px,
                "error_code": result.error_code,
                "shape_parameter": result.shape_parameter,
            }
        )
        return _StageResult(payload=result, diagnostics=diagnostics)

    def stage_qc() -> _StageResult:
        inp = ctx["input"]
        params = inp["params"]
        arr = ctx["contour"]["profile"]
        span_px = ctx["contour"]["span_px"]
        result = ctx["fit"]

        gravity = inp["gravity_m_s2"]
        gamma = None
        if result.ok and result.bond is not None and result.radius_px is not None:
            gamma = surface_tension(
                params.delta_rho_kg_m3,
                result.radius_px,
                params.px_size_mm,
                result.bond,
                gravity=gravity,
            )
        validity = assess(
            arr,
            result,
            px_size_mm=params.px_size_mm,
            delta_rho=params.delta_rho_kg_m3,
            needle_diameter_mm=params.needle_diameter_mm,
            volume_m3=params.volume_m3,
            gravity=gravity,
        )
        report = _combine_qc(
            [
                qc_fit(result, span_px=span_px),
                qc_bond(result.bond),
                qc_gamma(gamma),
                qc_calibration(params.px_size_mm),
                qc_validity_report(validity),
            ]
        )
        ctx["qc"] = report
        ctx["gamma"] = gamma
        ctx["validity"] = validity
        diagnostics = dict(common())
        diagnostics.update(
            {
                "qc": "qc_fit+qc_bond+qc_gamma+qc_calibration+qc_validity_report",
                "verdict": report.verdict,
                "n_items": len(report.items),
                "validity_verdict": getattr(validity, "verdict", None),
                "validity_codes": list(getattr(validity, "error_codes", ()) or ()),
                "rejected": [i.name for i in report.rejected()],
                "warnings": [i.name for i in report.warnings()],
            }
        )
        return _StageResult(payload=report, diagnostics=diagnostics)

    def stage_serialise() -> _StageResult:
        inp = ctx["input"]
        params = inp["params"]
        result = ctx["fit"]
        report = ctx["qc"]
        gamma = ctx.get("gamma")
        validity = ctx.get("validity")
        published = report.verdict != VERDICT_REJECT and gamma is not None and result.ok
        rms = result.rms_px
        radius_mm = (
            None
            if result.radius_px is None or params.px_size_mm is None
            else float(result.radius_px) * float(params.px_size_mm)
        )
        sample_payload = {
            "gamma_mN_m": float(gamma) if published else None,
            "bond": result.bond,
            "radius_px": result.radius_px,
            "radius_mm": radius_mm,
            "volume_uL": (None if params.volume_m3 is None else float(params.volume_m3) * 1e9),
            "gravity_m_s2": inp["gravity_m_s2"],
            "worthington": _check_value(validity, "worthington"),
            "fit_rms_px": (float(rms) if rms is not None and math.isfinite(rms) else None),
            "shape_parameter": result.shape_parameter,
            "published": published,
        }
        sample_diagnostics = dict(common())
        sample_diagnostics.update(
            {
                "fit": _fit_diagnostics(result),
                "validity": None if validity is None else to_jsonable(validity.to_dict()),
                "parameters": to_jsonable(params.to_dict()),
                "span_px": ctx["contour"]["span_px"],
                "qc": report.to_dict(),
            }
        )
        check_serialisable(
            {"payload": sample_payload, "diagnostics": sample_diagnostics, "qc": report.to_dict()}
        )
        ctx["serialise"] = {"payload": sample_payload, "diagnostics": sample_diagnostics}
        diagnostics = dict(common())
        diagnostics.update({"json_ok": True, "published": published})
        return _StageResult(
            payload={"payload": sample_payload, "diagnostics": sample_diagnostics},
            diagnostics=diagnostics,
        )

    stages = (
        (STAGE_INPUT, stage_input),
        (STAGE_CONTOUR, stage_contour),
        (STAGE_FIT, stage_fit),
        (STAGE_QC, stage_qc),
        (STAGE_SERIALISE, stage_serialise),
    )
    collector = _run_pipeline(stages)
    stages_tuple = tuple(collector.report.stages)
    qc = ctx.get("qc")
    serialised = ctx.get("serialise", {"payload": {}, "diagnostics": {}})

    sample = MeasurementSample(
        sample_id=record.sample_id,
        group_id=record.group_id,
        method=METHOD_INTERFACIAL_TENSION,
        status=_sample_status(stages_tuple, qc),
        stages=stages_tuple,
        qc=qc,
        diagnostics=serialised["diagnostics"],
        notes=(_TENSION_NOTE,),
        warnings=tuple(collector.warnings),
        measured=serialised["payload"],
    )

    run_diagnostics: dict[str, Any] = {
        "frame": ctx.get("input", {}).get("frame", frame),
        "method": method_name,
        "source": source,
        "fit": _fit_diagnostics(ctx.get("fit")),
        "validity": (
            None if ctx.get("validity") is None else to_jsonable(ctx["validity"].to_dict())
        ),
        "qc": None if qc is None else qc.to_dict(),
    }
    return WorkflowRun(
        workflow="interfacial_tension",
        stages=stages_tuple,
        samples=(sample,),
        qc=qc,
        inputs={
            "sample_id": record.sample_id,
            "group_id": record.group_id,
            "record_method": record.method,
            "px_size_mm": ctx.get("input", {}).get("params", PhysicalParameters()).px_size_mm,
            "delta_rho_kg_m3": ctx.get("input", {})
            .get("params", PhysicalParameters())
            .delta_rho_kg_m3,
            "gravity_m_s2": ctx.get("input", {}).get("gravity_m_s2", DEFAULT_GRAVITY_M_S2),
            "bond_bounds": [float(v) for v in bond_bounds],
        },
        provenance={
            "runner": "drop3d.workflows.runners.run_interfacial_tension",
            "fit": "drop3d.tensiometry.young_laplace_fit",
            "validity": "drop3d.validity.assess",
            "qc": "drop3d.workflows.qc (fit+bond+gamma+calibration+validity)",
        },
        diagnostics=run_diagnostics,
        notes=(_TENSION_NOTE,),
        warnings=tuple(collector.warnings),
        started_at=started_at,
        duration_s=time.perf_counter() - t0,
    )


# ------------------------------------------------------------------- fixtures
def run_fixture(
    fixture: Fixture, *, method: str = "circle", bond_bounds: tuple[float, float] = (1e-3, 20.0)
) -> WorkflowRun:
    """Run a single synthetic trial and attach the fixture's planted answers.

    Dispatches on the fixture: one carrying a ``bond`` is a pendant trial, one
    carrying a ``contact_angle_deg`` is a sessile trial.  The fixture's
    ``expected`` values and notes are added to the run's diagnostics, and the
    run keeps the explicit "synthetic plumbing" note.
    """
    if not isinstance(fixture, Fixture):
        raise TypeError(f"run_fixture expects a Fixture, got {type(fixture).__name__}")
    expected = dict(fixture.expected)
    if "bond" in expected:
        record = _record_from_pendant_fixture(fixture)
        run = run_interfacial_tension(
            record, np.asarray(fixture.points, dtype=float), bond_bounds=bond_bounds
        )
    elif "contact_angle_deg" in expected:
        record = _record_from_sessile_fixture(fixture)
        run = run_contact_angle(record, fixture.points_nx2(), method=method)
    else:
        raise ValueError(
            f"fixture {fixture.name!r} carries neither a bond number nor a contact "
            f"angle; its expected keys are {sorted(expected)}"
        )
    return _attach_fixture(run, fixture)


def _record_from_pendant_fixture(fixture: Fixture) -> SampleRecord:
    expected = fixture.expected
    metadata = PhysicalMetadata(
        delta_rho_kg_m3=expected.get("delta_rho_kg_m3"),
        px_size_mm=expected.get("px_size_mm"),
        needle_diameter_mm=expected.get("needle_diameter_mm"),
        volume_m3=expected.get("volume_m3"),
        gravity_m_s2=expected.get("gravity_m_s2"),
    )
    geometry = GeometryHints(frame=FRAME_IMAGE_PX)
    return SampleRecord(
        sample_id=f"synthetic-{fixture.name}",
        group_id=f"synthetic-{fixture.name}",
        method=METHOD_INTERFACIAL_TENSION,
        path=f"synthetic/{fixture.name}",
        metadata=metadata,
        geometry=geometry,
    )


def _record_from_sessile_fixture(fixture: Fixture) -> SampleRecord:
    return SampleRecord(
        sample_id=f"synthetic-{fixture.name}",
        group_id=f"synthetic-{fixture.name}",
        method=METHOD_CONTACT_ANGLE,
        path=f"synthetic/{fixture.name}",
        metadata=PhysicalMetadata(),
        geometry=fixture.geometry,
    )


def _attach_fixture(run: WorkflowRun, fixture: Fixture) -> WorkflowRun:
    diagnostics = dict(run.diagnostics)
    diagnostics["fixture"] = fixture.to_dict()
    diagnostics["expected"] = to_jsonable(dict(fixture.expected))
    notes = tuple(run.notes) + tuple(fixture.notes) + (_FIXTURE_NOTE,)
    return replace(run, diagnostics=diagnostics, notes=notes)
