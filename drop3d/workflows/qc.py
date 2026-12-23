"""Stage 4: quality control -- the checks the numeric core cannot make.

``drop3d.validity.assess`` already judges a pendant fit: point count, residual
RMS, bond range, Worthington conditioning, axisymmetry.  This module owns the
complementary set, the checks that depend on things only the *pipeline* knows:

* **Did the two branches agree?**  A sphere-cap fit on the left and the right of
  the same meridian must give the same angle; a disagreement means the contour,
  the baseline or the axis is wrong, and averaging the two would hide that behind
  a tidy mean.
* **Was the band usable at all?**  A band whose points are not monotone in ``z``
  (an overhang, or a contour that closed on itself) cannot define a contact
  tangent, and a band that is too thin makes the tangent noise.
* **Was the semantics claim honoured?**  ``advancing``/``receding`` are claims
  about how the drop was driven; if the record is labelled ``receding`` and the
  caller asked for the advancing angle, the honest answer is a refusal, not a
  number under the wrong heading.
* **Is the calibration plausible?**  A pixel size outside the range any
  microscope produces is almost always a unit slip, and a unit slip is invisible
  in every downstream number.

Verdicts are three-valued (``pass``/``warn``/``reject``) and combine by severity:
one ``reject`` out of twenty checks still means the measurement must not be
reported as a measurement.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from drop3d import validity

__all__ = [
    'DEFAULT_QC_THRESHOLDS', 'QCItem', 'QCReport', 'QCThresholds', 'VERDICT_ORDER',
    'VERDICT_PASS', 'VERDICT_REJECT', 'VERDICT_WARN', 'qc_angle_geometry',
    'qc_bond', 'qc_calibration', 'qc_fit', 'qc_gamma', 'qc_mode_claim',
    'qc_validity_report', 'worst_verdict',
]

VERDICT_PASS = 'pass'
VERDICT_WARN = 'warn'
VERDICT_REJECT = 'reject'
VERDICT_ORDER = (VERDICT_PASS, VERDICT_WARN, VERDICT_REJECT)


def worst_verdict(verdicts: Iterable[str]) -> str:
    """The most severe verdict (``pass`` for an empty sequence)."""
    rank = {v: i for i, v in enumerate(VERDICT_ORDER)}
    worst = VERDICT_PASS
    for verdict in verdicts:
        if verdict not in rank:
            raise ValueError(f'unknown verdict {verdict!r}; known: {VERDICT_ORDER}')
        if rank[verdict] > rank[worst]:
            worst = verdict
    return worst


@dataclass(frozen=True)
class QCThresholds:
    """Pipeline-level thresholds.

    ``max_rms_frac`` mirrors ``drop3d.validity.THRESHOLDS['max_rms_frac']`` rather
    than inventing a second number: the fit residual is judged once, by the
    module that already judges it, and this copy exists only so a caller can see
    and override it in one place.
    """

    min_band_points: int = 4
    asym_warn_deg: float = 3.0
    asym_reject_deg: float = 10.0
    gamma_warn_min_mN_m: float = 0.1
    gamma_warn_max_mN_m: float = 200.0
    px_size_warn_min_mm: float = 1e-5
    px_size_warn_max_mm: float = 1.0
    max_rms_frac: float = float(validity.THRESHOLDS.get('max_rms_frac', 0.02))
    min_points: int = int(validity.THRESHOLDS.get('min_points', 8))

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


DEFAULT_QC_THRESHOLDS = QCThresholds()


@dataclass(frozen=True)
class QCItem:
    """One check: what was compared to what, and what that means."""

    name: str
    verdict: str
    value: Any = None
    threshold: Any = None
    message: str = ''
    provenance: str = 'workflows.qc'

    def __post_init__(self) -> None:
        if self.verdict not in VERDICT_ORDER:
            raise ValueError(f'{self.name}: unknown verdict {self.verdict!r}')

    def to_dict(self) -> dict:
        return {'name': self.name, 'verdict': self.verdict, 'value': self.value,
                'threshold': self.threshold, 'message': self.message,
                'provenance': self.provenance}


@dataclass(frozen=True)
class QCReport:
    """A verdict plus every check that produced it."""

    items: tuple[QCItem, ...] = ()
    provenance: str = 'workflows.qc'

    @classmethod
    def from_items(cls, items: Sequence[QCItem], *, provenance: str = 'workflows.qc'
                   ) -> QCReport:
        return cls(items=tuple(items), provenance=provenance)

    @property
    def verdict(self) -> str:
        return worst_verdict(i.verdict for i in self.items)

    @property
    def ok(self) -> bool:
        return self.verdict != VERDICT_REJECT

    def failed(self, verdict: str = VERDICT_REJECT) -> tuple[QCItem, ...]:
        return tuple(i for i in self.items if i.verdict == verdict)

    def warnings(self) -> tuple[QCItem, ...]:
        return self.failed(VERDICT_WARN)

    def rejected(self) -> tuple[QCItem, ...]:
        return self.failed(VERDICT_REJECT)

    def reasons(self, verdict: str = VERDICT_REJECT) -> list[str]:
        return [f'{i.name}: {i.message}' for i in self.failed(verdict)]

    def to_dict(self) -> dict:
        return {'verdict': self.verdict, 'provenance': self.provenance,
                'n_items': len(self.items),
                'items': [i.to_dict() for i in self.items]}

    def summary(self) -> str:
        lines = [f'QC {self.verdict}:'] + [
            f'  [{i.verdict}] {i.name}: {i.message}' for i in self.items]
        return '\n'.join(lines)


def _item(name: str, ok: bool, message: str, *, value: Any = None,
          threshold: Any = None, severity: str = VERDICT_WARN,
          provenance: str = 'workflows.qc') -> QCItem:
    return QCItem(name=name, verdict=VERDICT_PASS if ok else severity, value=value,
                  threshold=threshold, message='' if ok else message,
                  provenance=provenance)


# ------------------------------------------------------------- contact angle
def qc_angle_geometry(theta_left: float | None, theta_right: float | None, *,
                      band_info: Mapping[str, Mapping[str, Any]] | None = None,
                      reversals: Mapping[str, int] | None = None,
                      thresholds: QCThresholds = DEFAULT_QC_THRESHOLDS
                      ) -> QCReport:
    """Check the geometry a contact angle was read from.

    The asymmetry check is the important one: it is the only cheap test that
    catches a wrong baseline or axis, because those shift the two branches'
    tangents in opposite directions while leaving each individual angle plausible.
    """
    items: list[QCItem] = []
    for side, theta in (('left', theta_left), ('right', theta_right)):
        items.append(_item(
            f'angle_{side}', theta is not None,
            f'the {side} branch produced no contact angle at all',
            value=theta, severity=VERDICT_REJECT))
        if theta is not None and not 0.0 < float(theta) < 180.0:
            items.append(_item(
                f'angle_{side}_range', False,
                f'{side} angle {theta!r} is outside (0, 180) degrees',
                value=theta, threshold=[0.0, 180.0], severity=VERDICT_REJECT))

    if theta_left is not None and theta_right is not None:
        asym = abs(float(theta_left) - float(theta_right))
        severity = (VERDICT_PASS if asym <= thresholds.asym_warn_deg
                    else VERDICT_WARN if asym < thresholds.asym_reject_deg
                    else VERDICT_REJECT)
        items.append(QCItem(
            name='left_right_asymmetry', verdict=severity, value=asym,
            threshold={'warn': thresholds.asym_warn_deg,
                       'reject': thresholds.asym_reject_deg},
            message=('' if severity == VERDICT_PASS else
                     f'left and right angles differ by {asym:.3f} deg, which points '
                     f'at the baseline or the symmetry axis rather than at the drop')))

    for side, info in (band_info or {}).items():
        n_band = int(info.get('n_band', 0))
        items.append(_item(
            f'band_points_{side}', n_band >= thresholds.min_band_points,
            f'only {n_band} points in the near-contact band on the {side} branch',
            value=n_band, threshold=thresholds.min_band_points,
            severity=VERDICT_REJECT))
        items.append(_item(
            f'band_monotone_{side}', bool(info.get('monotone', True)),
            f'the {side} band is not monotone in z, so its tangent is not the '
            f'contact tangent'))

    for side, count in (reversals or {}).items():
        items.append(_item(
            f'branch_reversals_{side}', int(count) == 0,
            f'the {side} branch reverses direction {count} time(s) in z; an '
            f'overhanging or closed contour is being read as a meridian',
            value=count, threshold=0))
    return QCReport.from_items(items)


def qc_mode_claim(mode: str, label: str | None, *, source: str = 'record'
                  ) -> QCReport:
    """Check that the requested semantics is the one the data claims.

    ``advancing`` and ``receding`` are not properties of a still frame; they are
    claims about how the drop was driven (needle advance, volume increase,
    tilt).  Asking for the advancing angle of a record labelled ``receding`` is
    answerable only as a refusal.
    """
    if label is None:
        return QCReport.from_items([_item(
            'mode_claim', False,
            f'no label on the {source} to confirm that the requested {mode!r} '
            f'measurement is the semantics the data was captured under; the value '
            f'is reported as requested semantics, not as an attributable claim',
            value=mode, severity=VERDICT_WARN)])
    same = label == mode
    return QCReport.from_items([_item(
        'mode_claim', same,
        f'the {source} is labelled {label!r} but {mode!r} was requested; the two '
        f'describe different driving histories, so the requested measurement is not '
        f'supported by this record', value={'requested': mode, 'label': label},
        severity=VERDICT_REJECT)])


def qc_calibration(px_size_mm: float | None, *,
                   thresholds: QCThresholds = DEFAULT_QC_THRESHOLDS) -> QCReport:
    """Plausibility of the pixel size, the one number that scales every length."""
    if px_size_mm is None:
        return QCReport.from_items([_item(
            'pixel_size', False, 'no pixel scale: lengths and angles that depend on '
            'a physical size cannot be produced', value=None,
            severity=VERDICT_WARN)])
    value = float(px_size_mm)
    inside = thresholds.px_size_warn_min_mm <= value <= thresholds.px_size_warn_max_mm
    return QCReport.from_items([_item(
        'pixel_size', inside,
        f'pixel size {value:g} mm/px is outside '
        f'[{thresholds.px_size_warn_min_mm:g}, {thresholds.px_size_warn_max_mm:g}]; '
        f'a unit slip (um vs mm, per-px vs px-per) is the usual cause',
        value=value, threshold=[thresholds.px_size_warn_min_mm,
                                thresholds.px_size_warn_max_mm])])


# -------------------------------------------------------- interfacial tension
def qc_fit(fit: Any, *, span_px: float | None = None,
           thresholds: QCThresholds = DEFAULT_QC_THRESHOLDS) -> QCReport:
    """Judge a ``drop3d.tensiometry.PendantFitResult`` at the pipeline level.

    ``span_px`` (the profile's own extent) turns the residual into a fraction,
    which is the only form of it that is comparable between image sizes.
    """
    items: list[QCItem] = []
    ok = bool(getattr(fit, 'ok', False))
    items.append(_item('fit_converged', ok,
                       f'the Young-Laplace fit did not converge: '
                       f'{getattr(fit, "error", None)!r}',
                       value=ok, severity=VERDICT_REJECT, provenance='fit'))
    n_points = int(getattr(fit, 'n_points', 0) or 0)
    items.append(_item('fit_points', n_points >= thresholds.min_points,
                       f'only {n_points} points reached the fit',
                       value=n_points, threshold=thresholds.min_points,
                       severity=VERDICT_REJECT))
    rms = getattr(fit, 'rms_px', None)
    if rms is not None and span_px is not None and span_px > 0:
        frac = float(rms) / float(span_px)
        items.append(_item(
            'fit_residual', frac <= thresholds.max_rms_frac,
            f'fit RMS {float(rms):.3f} px is {frac * 100:.2f}% of the profile span, '
            f'above the {thresholds.max_rms_frac * 100:.2f}% this pipeline accepts',
            value=frac, threshold=thresholds.max_rms_frac))
    elif rms is None:
        items.append(_item('fit_residual', False,
                           'the fit reports no residual RMS', value=None))
    return QCReport.from_items(items)


def qc_bond(bond: float | None, *, thresholds: QCThresholds = DEFAULT_QC_THRESHOLDS
            ) -> QCReport:
    """Bond number range, using ``drop3d.validity``'s own bounds."""
    lo = float(validity.THRESHOLDS.get('min_bond', 0.0))
    hi = float(validity.THRESHOLDS.get('max_bond', 20.0))
    if bond is None:
        return QCReport.from_items([_item('bond_range', False,
                                          'no bond number was fitted', value=None,
                                          severity=VERDICT_REJECT)])
    inside = lo <= float(bond) <= hi
    return QCReport.from_items([_item(
        'bond_range', inside,
        f'bond {float(bond):.4g} is outside [{lo:g}, {hi:g}]; outside this range the '
        f'Young-Laplace inversion is ill-conditioned',
        value=float(bond), threshold=[lo, hi])])


def qc_gamma(gamma_mN_m: float | None, *,
             thresholds: QCThresholds = DEFAULT_QC_THRESHOLDS) -> QCReport:
    """A plausibility window for surface tension, wide enough to be a unit check."""
    if gamma_mN_m is None:
        return QCReport.from_items([_item(
            'gamma_plausible', False, 'no surface tension was produced',
            value=None, severity=VERDICT_REJECT)])
    value = float(gamma_mN_m)
    if not math.isfinite(value) or value <= 0.0:
        return QCReport.from_items([_item(
            'gamma_plausible', False,
            f'surface tension {value!r} mN/m is not a physical magnitude',
            value=value, severity=VERDICT_REJECT)])
    inside = thresholds.gamma_warn_min_mN_m <= value <= thresholds.gamma_warn_max_mN_m
    return QCReport.from_items([_item(
        'gamma_plausible', inside,
        f'surface tension {value:g} mN/m is outside '
        f'[{thresholds.gamma_warn_min_mN_m:g}, {thresholds.gamma_warn_max_mN_m:g}] '
        f'mN/m; check the density contrast and the pixel scale',
        value=value, threshold=[thresholds.gamma_warn_min_mN_m,
                                thresholds.gamma_warn_max_mN_m])])


def qc_validity_report(report: Any, *, keep_failed_only: bool = True) -> QCReport:
    """Fold a ``drop3d.validity.ValidityReport`` into this module's vocabulary.

    ``validity`` owns the numeric thresholds; this only translates its verdict, so
    the two layers cannot drift into disagreeing about the same fit.
    """
    items: list[QCItem] = []
    checks = list(getattr(report, 'checks', ()) or ())
    for check in checks:
        passed = bool(getattr(check, 'passed', False))
        if passed and keep_failed_only:
            continue
        severity = (VERDICT_WARN if str(getattr(check, 'severity', 'hard')) == 'soft'
                    else VERDICT_REJECT)
        items.append(QCItem(
            name=str(getattr(check, 'name', 'validity_check')),
            verdict=VERDICT_PASS if passed else severity,
            value=getattr(check, 'value', None),
            threshold=getattr(check, 'threshold', None),
            message='' if passed else str(getattr(check, 'message', '')),
            provenance=f'validity.{getattr(check, "provenance", "assess")}'))
    if not items:
        items.append(QCItem(name='validity', verdict=VERDICT_PASS,
                            message='', provenance='validity.assess'))
    return QCReport.from_items(items, provenance='validity.assess')


def with_extra(report: QCReport, items: Sequence[QCItem]) -> QCReport:
    """A copy of ``report`` with more checks appended."""
    return replace(report, items=tuple(report.items) + tuple(items))


@dataclass(frozen=True)
class QCNote:
    """Free-form note attached to a result (kept out of QCItem's signature)."""

    text: str
    provenance: str = 'workflows.qc'
    fields: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {'text': self.text, 'provenance': self.provenance,
                'fields': dict(self.fields)}
