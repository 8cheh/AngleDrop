"""The five-stage skeleton every workflow in this package is built on.

A workflow here is a *fixed* pipeline with swappable parts:

===========  ==================================================================
stage        job
===========  ==================================================================
``input``    whatever the caller has (array, mapping, file path, manifest
             record) becomes one declared representation, or is refused with
             a reason
``contour``  segmentation / contour adaptation into the frame the method
             works in
``fit``      the actual physics or geometry
``qc``       decide whether the result may be reported at all
``serialise``turn the result into JSON-safe output, and prove it in the process
===========  ==================================================================

Why a skeleton at all
---------------------
The two methods in this package (contact angle, interfacial tension) share the
*seams* and nothing else.  Keeping the seams explicit means a stage can be
replaced, skipped or debugged on its own, and it means both methods fail in the
same vocabulary -- which is what makes a batch run's log readable.

Refusal is a status, not an exception
-------------------------------------
A stage either produces a value, or it says *why it cannot*:

``ok``           a value was produced
``not_ready``    the input could not support the stage (missing metadata,
                 a profile that stops short of the contact line, ...)
``unsupported``  this build deliberately does not implement it yet
``failed``       an exception was raised inside the stage
``skipped``      the caller turned the stage off

``not_ready`` and ``unsupported`` are raised with :class:`StageBlocked` and are
first-class outcomes: they are recorded, reported and serialised.  They are not
errors, and they are not silent.  The one thing that is *not* allowed is
inventing a value for a stage that could not run.

Exceptions are recorded, never swallowed
----------------------------------------
A genuine exception inside a stage is caught (:class:`StageCollector`), recorded
with its type, message and full traceback, and the stage returns no value.  The
run stops at that stage and the result carries the status ``failed`` plus the
traceback in its diagnostics.  ``KeyboardInterrupt`` and ``SystemExit`` are not
caught, because they are not stage failures.
"""
from __future__ import annotations

import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    'BLOCKING_STATUSES', 'STAGE_CONTOUR', 'STAGE_FIT', 'STAGE_INPUT',
    'STAGE_ORDER', 'STAGE_QC', 'STAGE_SERIALISE', 'STATUS_FAILED',
    'STATUS_NOT_READY', 'STATUS_OK', 'STATUS_SKIPPED', 'STATUS_UNSUPPORTED',
    'StageBlocked', 'StageCollector', 'StageOutcome', 'StageReport', 'StageStatus',
    'stage_lines',
]

STAGE_INPUT = 'input'
STAGE_CONTOUR = 'contour'
STAGE_FIT = 'fit'
STAGE_QC = 'qc'
STAGE_SERIALISE = 'serialise'

#: The order stages run in.  Published so a caller can grey out a stage in a
#: UI, or check that a custom pipeline kept the seams in a sensible order.
STAGE_ORDER = (STAGE_INPUT, STAGE_CONTOUR, STAGE_FIT, STAGE_QC, STAGE_SERIALISE)

STATUS_OK = 'ok'
STATUS_NOT_READY = 'not_ready'
STATUS_UNSUPPORTED = 'unsupported'
STATUS_FAILED = 'failed'
STATUS_SKIPPED = 'skipped'

#: Statuses a stage may *refuse* with.  ``failed`` is not here: it is what the
#: collector assigns to an exception, never something a stage chooses.
BLOCKING_STATUSES = (STATUS_NOT_READY, STATUS_UNSUPPORTED, STATUS_SKIPPED)

StageStatus = Literal['ok', 'not_ready', 'unsupported', 'failed', 'skipped']

#: Worst-case ordering, used to summarise a whole run in one status.  ``skipped``
#: ranks with ``ok`` because a stage the caller switched off is not a problem.
_SEVERITY = {
    STATUS_OK: 0,
    STATUS_SKIPPED: 0,
    STATUS_NOT_READY: 1,
    STATUS_UNSUPPORTED: 2,
    STATUS_FAILED: 3,
}

#: One-line marks for a terminal report, shared by every renderer in the package.
_MARKS = {
    STATUS_OK: 'ok ',
    STATUS_FAILED: 'FAIL',
    STATUS_NOT_READY: 'n/r',
    STATUS_UNSUPPORTED: 'n/s',
    STATUS_SKIPPED: '--',
}


def stage_lines(stages: Sequence[StageOutcome], indent: str = '  ') -> list[str]:
    """Render stage outcomes as aligned lines, for any report that needs them."""
    out = []
    for o in stages:
        mark = _MARKS.get(o.status, o.status[:4])
        detail = o.error or ''
        timing = f'({o.duration_s * 1e3:.0f} ms)' if o.duration_s else ''
        out.append(f'{indent}[{mark}] {o.stage:<10} {detail} {timing}'.rstrip())
    return out


class StageBlocked(Exception):
    """Raised by a stage to say "I cannot produce a value, and here is why".

    This is deliberately not an error path.  ``not_ready`` means the input or
    the metadata is insufficient; ``unsupported`` means this build does not
    implement the method yet.  Both are recorded in the run report with the
    message and diagnostics attached, so a caller sees the reason instead of a
    missing key.
    """

    def __init__(self, status: str, message: str, *,
                 diagnostics: dict | None = None) -> None:
        if status not in BLOCKING_STATUSES:
            raise ValueError(
                f'status must be one of {BLOCKING_STATUSES}, got {status!r}; '
                f'use StageCollector for real failures')
        super().__init__(message)
        self.status = status
        self.diagnostics = dict(diagnostics or {})


@dataclass
class StageOutcome:
    """What happened in one stage: its status, its reason, its diagnostics."""

    stage: str
    status: StageStatus = STATUS_OK
    error: str | None = None
    diagnostics: dict = field(default_factory=dict)
    duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    @property
    def blocked(self) -> bool:
        return self.status in BLOCKING_STATUSES

    def to_dict(self) -> dict:
        return {'stage': self.stage, 'status': self.status, 'ok': self.ok,
                'error': self.error, 'duration_s': round(float(self.duration_s), 4),
                'diagnostics': self.diagnostics}


@dataclass
class StageReport:
    """The ordered record of every stage a run attempted.

    It is serialisable on purpose: a batch run's value is largely in the report
    of the samples that *did not* produce a number.
    """

    stages: list[StageOutcome] = field(default_factory=list)

    def add(self, outcome: StageOutcome) -> StageOutcome:
        self.stages.append(outcome)
        return outcome

    def outcome(self, stage: str) -> StageOutcome | None:
        for o in self.stages:
            if o.stage == stage:
                return o
        return None

    def diagnostics(self, stage: str) -> dict:
        o = self.outcome(stage)
        return dict(o.diagnostics) if o is not None else {}

    def stage_status(self, stage: str) -> StageStatus | None:
        o = self.outcome(stage)
        return None if o is None else o.status

    @property
    def failed(self) -> list[StageOutcome]:
        return [o for o in self.stages if o.status == STATUS_FAILED]

    @property
    def blocked(self) -> list[StageOutcome]:
        return [o for o in self.stages if o.blocked]

    @property
    def status(self) -> StageStatus:
        """Worst status across the stages, or ``ok`` if nothing ran."""
        worst = STATUS_OK
        for o in self.stages:
            if _SEVERITY[o.status] > _SEVERITY[worst]:
                worst = o.status
        return worst

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    @property
    def reason(self) -> str:
        """The first stage that was not ok, with its message.

        A single line, because that is what a batch log has room for; the full
        per-stage diagnostics stay available through :meth:`diagnostics`.
        """
        for o in self.stages:
            if not o.ok and o.status != STATUS_SKIPPED:
                return f'{o.stage}: {o.error or o.status}'
        return ''

    def to_dict(self) -> dict:
        return {'status': self.status, 'ok': self.ok, 'reason': self.reason,
                'stages': [o.to_dict() for o in self.stages]}

    def report(self) -> str:
        return '\n'.join(stage_lines(self.stages))


@dataclass
class StageCollector:
    """Runs stages in order, recording values, refusals and exceptions.

    A stage is a zero-argument callable.  Anything it needs is closed over by
    the caller, which keeps the stage itself a plain function that can be tested
    without the pipeline around it.
    """

    report: StageReport = field(default_factory=StageReport)
    warnings: list[str] = field(default_factory=list)

    @property
    def status(self) -> StageStatus:
        return self.report.status

    @property
    def ok(self) -> bool:
        return self.report.ok

    @property
    def reason(self) -> str:
        return self.report.reason

    def run(self, stage: str, fn: Callable[[], Any]) -> Any | None:
        """Run one stage.  Returns its value, or ``None`` if it did not produce one.

        ``None`` is unambiguous here: a stage that legitimately has nothing to
        return should return an empty container instead, because ``None`` means
        "look at the report".
        """
        t0 = time.perf_counter()
        try:
            value = fn()
        except StageBlocked as refused:
            self._record(stage, refused.status, str(refused), refused.diagnostics, t0)
            return None
        except Exception as exc:                      # noqa: BLE001 - recorded below
            self._record(stage, STATUS_FAILED, f'{type(exc).__name__}: {exc}',
                         {'traceback': traceback.format_exc()}, t0)
            return None
        self._record(stage, STATUS_OK, None, _diagnostics_of(value), t0)
        self.warnings.extend(_warnings_of(value))
        return value

    def skip(self, stage: str, reason: str) -> StageOutcome:
        """Record a stage that could not run because an earlier one produced nothing.

        ``skipped`` is not a failure: it keeps the report's shape (every stage
        appears, in order) and its reason, without claiming a stage was attempted.
        """
        return self._record(stage, STATUS_SKIPPED, reason, {}, time.perf_counter())

    def _record(self, stage: str, status: str, error: str | None,
                diagnostics: dict, t0: float) -> StageOutcome:
        return self.report.add(StageOutcome(
            stage=stage, status=status, error=error,
            diagnostics=dict(diagnostics or {}),
            duration_s=time.perf_counter() - t0))


def _diagnostics_of(value: Any) -> dict:
    """A stage payload may carry ``diagnostics``; a plain value carries none."""
    diag = getattr(value, 'diagnostics', None)
    return dict(diag) if isinstance(diag, dict) else {}


def _warnings_of(value: Any) -> list[str]:
    warn = getattr(value, 'warnings', None)
    return [str(w) for w in warn] if isinstance(warn, list) else []
