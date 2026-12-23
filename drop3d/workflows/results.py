"""Structured results: the status vocabulary, the run containers, JSON output.

Three vocabularies meet in this package and are kept apart on purpose:

* **stage status** -- ``ok``, ``skipped``, ``not_ready``, ``unsupported``,
  ``failed`` -- describes what happened while *running*; it is owned by
  :mod:`drop3d.workflows.stages`.
* **sample status** adds ``invalid``: every stage ran and produced numbers, but
  QC rejected them.  "I measured 143 degrees and I do not believe it" is a
  different outcome from "the input file was missing", and collapsing the two
  into one word loses the distinction that decides what a reader does next.
* **QC verdict** -- ``pass``, ``warn``, ``reject`` -- is owned by
  :mod:`drop3d.workflows.qc`.  :func:`verdict_to_status` is the only place that
  translates a verdict into a status.

A status here is *derived*, never chosen: :func:`status_from` takes the worst of
the stages and samples that went into a run.  Overriding it is possible and has
to be explicit.

Everything in this module is ``to_dict``/``to_json``-capable, and
``to_json`` refuses NaN: a report file that cannot be parsed is worse than one
that fails loudly at the point where the nonsense was produced.
"""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from drop3d.workflows.qc import VERDICT_PASS, VERDICT_REJECT, VERDICT_WARN
from drop3d.workflows.stages import (
    STATUS_FAILED,
    STATUS_NOT_READY,
    STATUS_OK,
    STATUS_SKIPPED,
    STATUS_UNSUPPORTED,
    StageOutcome,
    stage_lines,
)

__all__ = [
    'STATUS_FAILED', 'STATUS_INVALID', 'STATUS_NOT_READY', 'STATUS_OK',
    'STATUS_ORDER', 'STATUS_SKIPPED', 'STATUS_UNSUPPORTED', 'STATUSES',
    'SampleResult', 'StatusError', 'WorkflowRun', 'check_serialisable',
    'downgrade', 'status_from', 'to_json', 'to_jsonable', 'utc_now_iso',
    'verdict_to_status', 'worst_status',
]

#: A run that produced numbers and then refused to stand behind them.
STATUS_INVALID = 'invalid'

#: All statuses, ordered from best to worst.  ``worst_status`` walks this list.
#: ``skipped`` ranks with ``ok``: a stage the caller switched off, or one that had
#: nothing to do, is not a problem to report.
STATUS_ORDER = (STATUS_OK, STATUS_SKIPPED, STATUS_INVALID, STATUS_NOT_READY,
                STATUS_UNSUPPORTED, STATUS_FAILED)
STATUSES = STATUS_ORDER

_SEVERITY = {status: rank for rank, status in enumerate(STATUS_ORDER)}


class StatusError(ValueError):
    """An unknown status was requested."""


def worst_status(statuses: Iterable[str]) -> str:
    """The most severe status in ``statuses`` (``ok`` for an empty sequence)."""
    worst = STATUS_OK
    for status in statuses:
        if status not in _SEVERITY:
            raise StatusError(f'unknown status {status!r}; known: {STATUS_ORDER}')
        if _SEVERITY[status] > _SEVERITY[worst]:
            worst = status
    return worst


def downgrade(status: str, floor: str) -> str:
    """``status``, but never better than ``floor`` (used when QC refuses)."""
    if status not in _SEVERITY or floor not in _SEVERITY:
        raise StatusError(f'unknown status in downgrade({status!r}, {floor!r})')
    return floor if _SEVERITY[floor] > _SEVERITY[status] else status


def status_from(*, stages: Iterable[StageOutcome] = (),
                samples: Iterable[Any] = ()) -> str:
    """The worst status among ``stages`` and ``samples``.

    This is the one place a run's status comes from.  A sample that never ran
    (``not_ready``) and a sample whose QC rejected it (``invalid``) both count,
    and the more severe of the two wins.
    """
    statuses = [o.status for o in stages]
    statuses += [str(getattr(s, 'status', STATUS_OK)) for s in samples]
    return worst_status(statuses)


def verdict_to_status(verdict: str) -> str:
    """Map a QC verdict onto a sample status.

    ``warn`` maps to ``ok`` on purpose: a warning is a number the pipeline is
    willing to stand behind, with a caveat attached; only ``reject`` withholds
    the number.
    """
    if verdict in (VERDICT_PASS, VERDICT_WARN):
        return STATUS_OK
    if verdict == VERDICT_REJECT:
        return STATUS_INVALID
    raise StatusError(f'unknown QC verdict {verdict!r}')


def utc_now_iso() -> str:
    """A UTC timestamp for a run, in the one format every report uses."""
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


# ------------------------------------------------------------------- results
@dataclass(frozen=True)
class SampleResult:
    """One sample's outcome: what was measured, and what QC said about it."""

    sample_id: str
    method: str = ''
    status: str = STATUS_OK
    group_id: str | None = None
    stages: tuple[StageOutcome, ...] = ()
    qc: Any = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in _SEVERITY:
            raise StatusError(f'sample {self.sample_id!r}: unknown status '
                              f'{self.status!r}; known: {STATUS_ORDER}')

    # -- views
    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    @property
    def qc_verdict(self) -> str | None:
        return getattr(self.qc, 'verdict', None)

    def stage(self, name: str) -> StageOutcome | None:
        for outcome in self.stages:
            if outcome.stage == name:
                return outcome
        return None

    def reasons(self) -> list[str]:
        """Why this sample is not ``ok``, in the order a reader should read them."""
        out: list[str] = []
        for outcome in self.stages:
            if not outcome.ok and outcome.status != STATUS_SKIPPED:
                out.append(f'{outcome.stage}: {outcome.error or outcome.status}')
        for check in getattr(self.qc, 'failed', lambda *_a: ())():
            message = getattr(check, 'message', '') or getattr(check, 'name', '')
            out.append(f'qc.{check.name}: {message}')
        return out

    def payload(self) -> dict:
        """Subclass-specific fields; the base class adds the shared ones."""
        return {}

    def to_dict(self) -> dict:
        out = {
            'sample_id': self.sample_id, 'group_id': self.group_id,
            'method': self.method, 'status': self.status, 'ok': self.ok,
            'qc_verdict': self.qc_verdict, 'qc': to_jsonable(self.qc),
            'stages': [s.to_dict() for s in self.stages],
            'diagnostics': to_jsonable(self.diagnostics),
            'notes': list(self.notes), 'warnings': list(self.warnings),
            'reasons': self.reasons(),
        }
        out.update(to_jsonable(self.payload()))
        return out

    def to_json(self, *, indent: int | None = 2) -> str:
        return to_json(self, indent=indent)


@dataclass(frozen=True)
class WorkflowRun:
    """A whole run: its stages, its samples, and how to reproduce it."""

    workflow: str
    status: str | None = None
    stages: tuple[StageOutcome, ...] = ()
    samples: tuple[SampleResult, ...] = ()
    qc: Any = None
    inputs: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    started_at: str = ''
    duration_s: float = 0.0

    def __post_init__(self) -> None:
        if self.status is None:
            # Derived, because a hand-set status is how a report starts lying.
            object.__setattr__(self, 'status',
                               status_from(stages=self.stages, samples=self.samples))
        elif self.status not in _SEVERITY:
            raise StatusError(f'run {self.workflow!r}: unknown status '
                              f'{self.status!r}; known: {STATUS_ORDER}')

    @classmethod
    def from_stages(cls, workflow: str, stages: Sequence[StageOutcome],
                    **kwargs: Any) -> WorkflowRun:
        return cls(workflow=workflow, stages=tuple(stages), **kwargs)

    # -- views
    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    @property
    def reason(self) -> str:
        """The first thing that went wrong, in one line (``''`` if nothing did)."""
        for outcome in self.stages:
            if not outcome.ok and outcome.status != STATUS_SKIPPED:
                return f'{outcome.stage}: {outcome.error or outcome.status}'
        for sample in self.samples:
            if sample.status != STATUS_OK:
                reasons = sample.reasons()
                detail = reasons[0] if reasons else str(sample.status)
                return f'{sample.sample_id}: {detail}'
        return ''

    @property
    def failed_stages(self) -> tuple[StageOutcome, ...]:
        return tuple(o for o in self.stages if o.status == STATUS_FAILED)

    def stage(self, name: str) -> StageOutcome | None:
        for outcome in self.stages:
            if outcome.stage == name:
                return outcome
        return None

    def sample(self, sample_id: str) -> SampleResult | None:
        for sample in self.samples:
            if sample.sample_id == sample_id:
                return sample
        return None

    def payload(self) -> dict:
        """Subclass-specific fields; the base class adds the shared ones."""
        return {}

    def to_dict(self) -> dict:
        out = {
            'workflow': self.workflow, 'status': self.status, 'ok': self.ok,
            'reason': self.reason,
            'started_at': self.started_at,
            'duration_s': round(float(self.duration_s), 4),
            'stages': [s.to_dict() for s in self.stages],
            'samples': [s.to_dict() for s in self.samples],
            'qc': to_jsonable(self.qc),
            'inputs': to_jsonable(self.inputs),
            'provenance': to_jsonable(self.provenance),
            'diagnostics': to_jsonable(self.diagnostics),
            'notes': list(self.notes), 'warnings': list(self.warnings),
        }
        out.update(to_jsonable(self.payload()))
        return out

    def to_json(self, *, indent: int | None = 2) -> str:
        return to_json(self, indent=indent)

    def summary(self) -> str:
        """A few lines for a terminal: status, stages, then anything unusual."""
        head = f'{self.workflow}: {self.status}'
        if self.samples:
            counts: dict[str, int] = {}
            for sample in self.samples:
                counts[sample.status] = counts.get(sample.status, 0) + 1
            detail = ', '.join(f'{k} {v}' for k, v in sorted(counts.items()))
            head += f'  ({len(self.samples)} sample(s): {detail})'
        lines = [head, *stage_lines(self.stages)]
        if self.reason:
            lines.append(f'  reason: {self.reason}')
        lines.extend(f'  note: {note}' for note in self.notes)
        lines.extend(f'  warn: {w}' for w in self.warnings)
        return '\n'.join(lines)


# ------------------------------------------------------------ serialisation
def to_jsonable(obj: Any) -> Any:
    """Convert numpy scalars/arrays, dataclasses and paths into JSON-safe values."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, 'to_dict'):
        return to_jsonable(obj.to_dict())
    return repr(obj)


def to_json(obj: Any, *, indent: int | None = 2) -> str:
    """``json.dumps`` for the result objects in this package.

    ``allow_nan=False``: a NaN that reaches a report file is a bug, and emitting
    bare ``NaN`` (which is not JSON) hides it until something else tries to read
    the file.
    """
    return json.dumps(to_jsonable(obj), indent=indent, sort_keys=False,
                      allow_nan=False, default=repr)


def check_serialisable(obj: Any, *, indent: int | None = None) -> str:
    """``to_json`` as an assertion: raises where a value cannot be written out.

    Used by the trial scripts and tests to hold the promise that a result can be
    logged, without writing a file to find out.
    """
    return to_json(obj, indent=indent)
