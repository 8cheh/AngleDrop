"""The smallest data contract the two workflows share: one record per measurement.

Every workflow in this package consumes a :class:`SampleRecord`.  The record is
deliberately tiny -- identity, grouping, method, a path, a label, and the
physical metadata a method cannot run without -- because a contract that is hard
to fill in is a contract that gets filled in wrongly.

Three rules this module enforces rather than documents
------------------------------------------------------
**Grouping is structural, not a convenience.**  ``group_id`` names the physical
unit the statistics are about: one drop, one position, one recording session.
Every frame of the same drop carries the same ``group_id``, and frames are the
reason the field exists -- splitting a video's frames across train and test is
the classic way to report a validation score that measures nothing.  The loader
therefore refuses two records that share a path but disagree about the group,
refuses a duplicate ``(group_id, frame_index)`` pair, and refuses a ``group_id``
that spans two methods.

**Paths are never resolved against the working directory.**  A record may carry
a relative path, but then it can only be turned into a file location with an
explicit ``data_root`` (or a manifest file's own directory, which is the
convention this module documents).  A relative path with no root is an error
that names the reason: no labelled dataset has been confirmed as present in this
repository, so a "reasonable default" root does not exist.  Guessing "." is how
a pipeline ends up silently reading the wrong directory.

**Labels are claims, and claims are typed.**  ``status`` says whether the record
is annotated at all (``labelled``/``unlabelled``/``excluded``), and for contact
angles ``label`` is restricted to the three admissible semantics
(``advancing``/``receding``/``static``).  A free-form label on a contact-angle
record is rejected, because "adv" and "advancing" reaching different code paths
is precisely the class of bug this contract is meant to prevent.
"""
from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

__all__ = [
    'BRANCHES', 'BRANCHES_AUTO', 'BRANCHES_FULL', 'BRANCHES_MERIDIAN',
    'FRAME_BASELINE_RZ', 'FRAME_IMAGE_PX', 'FRAMES', 'GeometryHints',
    'GroupSplit', 'METHODS', 'METHOD_CONTACT_ANGLE', 'METHOD_INTERFACIAL_TENSION',
    'MODES', 'MODE_ADVANCING', 'MODE_RECEDING', 'MODE_STATIC', 'ManifestError',
    'PhysicalMetadata', 'RECORD_EXCLUDED', 'RECORD_LABELLED', 'RECORD_STATUSES',
    'RECORD_UNLABELLED', 'UNCONFIRMED_DATA_ROOT', 'SampleManifest',
    'SampleRecord', 'group_leakage', 'load_manifest', 'split_by_group',
]

# --------------------------------------------------------------- vocabularies
METHOD_CONTACT_ANGLE = 'contact_angle'
METHOD_INTERFACIAL_TENSION = 'interfacial_tension'
METHODS = (METHOD_CONTACT_ANGLE, METHOD_INTERFACIAL_TENSION)

#: Contact-angle semantics.  ``advancing``/``receding`` are *claims about how the
#: drop was driven*, not measurements a single static profile can support; see
#: ``docs/plan/pipeline-contract.md`` section 3.
MODE_ADVANCING = 'advancing'
MODE_RECEDING = 'receding'
MODE_STATIC = 'static'
MODES = (MODE_ADVANCING, MODE_RECEDING, MODE_STATIC)

RECORD_LABELLED = 'labelled'
RECORD_UNLABELLED = 'unlabelled'
RECORD_EXCLUDED = 'excluded'
RECORD_STATUSES = (RECORD_LABELLED, RECORD_UNLABELLED, RECORD_EXCLUDED)

#: The frame a contour is expressed in.
#:
#: ``image_px``: ``(x, y)`` pixels, ``y`` increasing downwards -- what
#: ``drop3d.segmentation.extract_profile`` returns and what
#: ``drop3d.tensiometry.young_laplace_fit`` expects.
#:
#: ``baseline_rz``: ``(r, z)`` with ``z`` measured *up* from the substrate plane
#: and ``r`` signed about the symmetry axis (negative on the left branch), which
#: is the frame ``drop3d.fitting.circle_contact`` and ``angle_from_tangent``
#: are written against.
FRAME_IMAGE_PX = 'image_px'
FRAME_BASELINE_RZ = 'baseline_rz'
FRAMES = (FRAME_IMAGE_PX, FRAME_BASELINE_RZ)

BRANCHES_AUTO = 'auto'
BRANCHES_MERIDIAN = 'meridian'
BRANCHES_FULL = 'full'
BRANCHES = (BRANCHES_AUTO, BRANCHES_MERIDIAN, BRANCHES_FULL)

#: Why a relative record path needs an explicit root.  Kept as a module constant
#: so the error text, the docstring and the test that checks the refusal all
#: quote the same sentence.
UNCONFIRMED_DATA_ROOT = (
    'no labelled dataset directory has been confirmed to exist in this '
    'repository, so there is no default root for a relative path; pass '
    'data_root=... (or data_root=... to SampleManifest.from_json, or give an '
    'absolute path)'
)


class ManifestError(ValueError):
    """A manifest or record is missing a required field or carries a bad value.

    Raised at parse time, with every problem found listed at once: a manifest
    with one bad record is usually a manifest with one bad *habit*, and fixing
    the errors one run at a time is how that habit survives.
    """


# ------------------------------------------------------------------- metadata
@dataclass(frozen=True)
class PhysicalMetadata:
    """The physically meaningful inputs a method cannot invent.

    Every field is optional here and required *by a method*: the interfacial
    tension flow refuses to report a surface tension without a pixel scale and a
    density contrast, and says which one is missing.  Validation rejects values
    that are present but impossible (a negative density contrast, a zero pixel
    size) rather than carrying them into the numerics.
    """

    #: Density difference between the two phases, kg/m^3.
    delta_rho_kg_m3: float | None = None
    #: Millimetres per pixel.  Note the direction: this is *not* px/mm.
    px_size_mm: float | None = None
    #: Outer diameter of the holder (needle or capillary), mm.
    needle_diameter_mm: float | None = None
    #: Drop volume, m^3.
    volume_m3: float | None = None
    temperature_c: float | None = None
    gravity_m_s2: float | None = None
    inner_phase: str | None = None
    outer_phase: str | None = None
    #: Reference value, when one is known.  Only ever used to *report* an error;
    #: it must never reach a fit.
    reference_gamma_mN_m: float | None = None
    reference_theta_deg: float | None = None
    #: Anything else the caller needs to carry; never interpreted here.
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        problems: list[str] = []
        for name in ('delta_rho_kg_m3', 'px_size_mm', 'needle_diameter_mm',
                     'volume_m3', 'gravity_m_s2', 'reference_gamma_mN_m'):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f'{name} must be a number, got {value!r}')
            elif not math.isfinite(float(value)) or float(value) <= 0.0:
                problems.append(f'{name} must be a finite positive number, got {value!r}')
        if self.temperature_c is not None and (
                isinstance(self.temperature_c, bool)
                or not isinstance(self.temperature_c, (int, float))
                or not math.isfinite(float(self.temperature_c))):
            problems.append(f'temperature_c must be a number, got {self.temperature_c!r}')
        if self.reference_theta_deg is not None and not (
                isinstance(self.reference_theta_deg, (int, float))
                and not isinstance(self.reference_theta_deg, bool)
                and math.isfinite(float(self.reference_theta_deg))
                and 0.0 <= float(self.reference_theta_deg) <= 180.0):
            problems.append(
                f'reference_theta_deg must be within [0, 180], got {self.reference_theta_deg!r}')
        if not isinstance(self.extra, Mapping):
            problems.append('extra must be a mapping')
        if problems:
            raise ManifestError('; '.join(problems))

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any] | None) -> PhysicalMetadata:
        """Parse metadata, routing keys this version does not know into ``extra``.

        Unknown keys are kept rather than rejected: a manifest written for a
        newer version must not fail on an older build, and the value is more
        useful stored than dropped.
        """
        if obj is None:
            return cls()
        if not isinstance(obj, Mapping):
            raise ManifestError(f'metadata must be a mapping, got {type(obj).__name__}')
        known = {f.name for f in fields(cls)} - {'extra'}
        values = {k: v for k, v in obj.items() if k in known}
        unknown = {k: v for k, v in obj.items() if k not in known}
        return cls(extra=dict(unknown), **values)

    def to_dict(self) -> dict:
        out = {f.name: getattr(self, f.name) for f in fields(self) if f.name != 'extra'}
        out['extra'] = dict(self.extra)
        return out

    @property
    def pixel_scale_px_per_mm(self) -> float | None:
        """The same calibration in the other direction, for reporting only."""
        if self.px_size_mm is None:
            return None
        return 1.0 / float(self.px_size_mm)

    @property
    def volume_uL(self) -> float | None:
        """Volume in microlitres (1 uL = 1e-9 m^3), for reporting only."""
        if self.volume_m3 is None:
            return None
        return float(self.volume_m3) * 1e9


@dataclass(frozen=True)
class GeometryHints:
    """Where the drop sits in the frame, when the file itself cannot say.

    These are hints, not measurements: a hint that is wrong produces a wrong
    angle, which is why a hint that is *missing* is refused rather than
    defaulted.  The transparent alternative -- detecting the substrate line from
    the image -- is a real method and is deliberately not implemented in this
    version (see ``docs/plan/modular-workflows.md``).
    """

    frame: str | None = None
    #: Substrate coordinate: ``y`` for ``image_px``, ``z`` for ``baseline_rz``.
    baseline: float | None = None
    #: Symmetry axis coordinate: ``x`` for ``image_px``, ``r`` for ``baseline_rz``.
    axis: float | None = None
    #: Whether the contour holds one branch or two; see
    #: ``drop3d.workflows.contours.baseline_contour``.
    branches: str | None = None
    #: Fraction of the drop height used for the near-contact fit band.
    band_frac: float | None = None
    #: Substrate line slope relative to the image axes, degrees.  Only meaningful
    #: for ``image_px``; a tilted substrate that is not declared shifts every
    #: angle by the tilt.
    baseline_tilt_deg: float | None = None

    def __post_init__(self) -> None:
        problems: list[str] = []
        if self.frame is not None and self.frame not in FRAMES:
            problems.append(f'frame must be one of {FRAMES}, got {self.frame!r}')
        if self.branches is not None and self.branches not in BRANCHES:
            problems.append(f'branches must be one of {BRANCHES}, got {self.branches!r}')
        if self.band_frac is not None and not (
                isinstance(self.band_frac, (int, float)) and not isinstance(self.band_frac, bool)
                and 0.0 < float(self.band_frac) <= 1.0):
            problems.append(f'band_frac must be within (0, 1], got {self.band_frac!r}')
        for name in ('baseline', 'axis', 'baseline_tilt_deg'):
            value = getattr(self, name)
            if value is not None and (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))):
                problems.append(f'{name} must be a finite number, got {value!r}')
        if problems:
            raise ManifestError('; '.join(problems))

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any] | None) -> GeometryHints:
        if obj is None:
            return cls()
        if not isinstance(obj, Mapping):
            raise ManifestError(f'geometry must be a mapping, got {type(obj).__name__}')
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(obj) - known)
        if unknown:
            raise ManifestError(
                f'unknown geometry hints {unknown}; known hints are {sorted(known)}. '
                f'Geometry hints are read by a method, so a misspelled hint is a '
                f'silently missing input rather than a harmless extra.')
        return cls(**{k: v for k, v in obj.items() if k in known})

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# --------------------------------------------------------------------- record
@dataclass(frozen=True)
class SampleRecord:
    """One measurement the pipeline may run: identity, grouping, inputs, metadata.

    ``sample_id`` identifies the record (a frame, a file, a capture); ``group_id``
    identifies the physical unit the statistics are about.  Both are required,
    and they are allowed to be equal -- a single still of a single drop is its
    own group.  See the module docstring for why the pair exists.
    """

    sample_id: str
    group_id: str
    method: str
    path: str
    label: str | None = None
    status: str = RECORD_UNLABELLED
    metadata: PhysicalMetadata = field(default_factory=PhysicalMetadata)
    geometry: GeometryHints = field(default_factory=GeometryHints)
    #: Position of this record inside its group, when the group is a video.
    #: Unique per group, which is what makes frame leakage detectable.
    frame_index: int | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any], *, index: int | None = None) -> SampleRecord:
        """Parse one record, or refuse with everything that is wrong with it."""
        where = f'record[{index}]' if index is not None else 'record'
        if not isinstance(obj, Mapping):
            raise ManifestError(f'{where}: expected a mapping, got {type(obj).__name__}')
        problems: list[str] = []

        def required_text(key: str) -> str | None:
            value = obj.get(key)
            if not isinstance(value, str) or not value.strip():
                problems.append(f'{where}: {key!r} is required and must be a '
                                f'non-empty string (got {value!r})')
                return None
            return value

        sample_id = required_text('sample_id')
        group_id = required_text('group_id')
        path = required_text('path')

        method = obj.get('method')
        if method not in METHODS:
            problems.append(f'{where}: method must be one of {METHODS}, got {method!r}')

        status = obj.get('status', RECORD_UNLABELLED)
        if status not in RECORD_STATUSES:
            problems.append(f'{where}: status must be one of {RECORD_STATUSES}, got {status!r}')

        label = obj.get('label')
        if label is not None:
            if not isinstance(label, str) or not label.strip():
                problems.append(f'{where}: label must be a non-empty string or absent, '
                                f'got {label!r}')
            elif method == METHOD_CONTACT_ANGLE and label not in MODES:
                # A contact-angle label *is* the semantics: it says how the drop
                # was driven, and guessing which of the three was meant is how a
                # receding angle ends up averaged into an advancing set.
                problems.append(
                    f'{where}: a {METHOD_CONTACT_ANGLE} label must be one of {MODES} '
                    f'(it states the contact-line semantics), got {label!r}')

        frame_index = obj.get('frame_index')
        if frame_index is not None and (isinstance(frame_index, bool)
                                        or not isinstance(frame_index, int)
                                        or frame_index < 0):
            problems.append(f'{where}: frame_index must be a non-negative integer '
                            f'or absent, got {frame_index!r}')

        extra = obj.get('extra', {})
        if not isinstance(extra, Mapping):
            problems.append(f'{where}: extra must be a mapping, got {type(extra).__name__}')

        metadata = None
        geometry = None
        try:
            metadata = PhysicalMetadata.from_dict(obj.get('metadata'))
        except ManifestError as exc:
            problems.append(f'{where}: metadata: {exc}')
        try:
            geometry = GeometryHints.from_dict(obj.get('geometry'))
        except ManifestError as exc:
            problems.append(f'{where}: geometry: {exc}')

        # Keys this version does not know are kept rather than rejected, for the
        # same reason as in PhysicalMetadata: a newer manifest must not fail on
        # an older build.
        unknown = sorted(set(obj) - {'sample_id', 'group_id', 'method', 'path', 'label',
                                     'status', 'metadata', 'geometry', 'frame_index',
                                     'extra'})

        if problems:
            raise ManifestError('; '.join(problems))
        assert sample_id is not None and group_id is not None  # implied by `problems`
        assert path is not None and metadata is not None and geometry is not None
        merged_extra = dict(extra)
        for key in unknown:
            merged_extra.setdefault(key, obj[key])
        return cls(sample_id=sample_id, group_id=group_id, method=str(method),
                   path=path, label=label, status=str(status), metadata=metadata,
                   geometry=geometry, frame_index=frame_index, extra=merged_extra)

    def to_dict(self) -> dict:
        return {'sample_id': self.sample_id, 'group_id': self.group_id,
                'method': self.method, 'path': self.path, 'label': self.label,
                'status': self.status, 'frame_index': self.frame_index,
                'metadata': self.metadata.to_dict(),
                'geometry': self.geometry.to_dict(),
                'extra': dict(self.extra)}

    def resolve_path(self, data_root: str | Path | None = None) -> str:
        """Absolute file location, or :class:`ManifestError` explaining the gap."""
        return resolve_path(self.path, data_root)


def resolve_path(path: str, data_root: str | Path | None = None) -> str:
    """Resolve a record path without ever consulting the working directory."""
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    if data_root is None:
        raise ManifestError(f'{path!r} is a relative path and {UNCONFIRMED_DATA_ROOT}')
    return str(Path(data_root) / candidate)


# ---------------------------------------------------------------------- split
@dataclass(frozen=True)
class GroupSplit:
    """A train/test partition of records that never splits a group."""

    train: tuple[SampleRecord, ...] = ()
    test: tuple[SampleRecord, ...] = ()
    test_groups: tuple[str, ...] = ()
    train_groups: tuple[str, ...] = ()
    test_frac: float = 0.0
    seed: int = 0
    notes: tuple[str, ...] = ()

    @property
    def n_train(self) -> int:
        return len(self.train)

    @property
    def n_test(self) -> int:
        return len(self.test)

    def leakage(self) -> list[str]:
        """Groups present on both sides.  Must be empty; asserted by the splitter."""
        return group_leakage(self.train, self.test)

    def to_dict(self) -> dict:
        return {'n_train': self.n_train, 'n_test': self.n_test,
                'test_frac': self.test_frac, 'seed': self.seed,
                'train_groups': list(self.train_groups),
                'test_groups': list(self.test_groups),
                'leakage': self.leakage(), 'notes': list(self.notes),
                'train': [r.sample_id for r in self.train],
                'test': [r.sample_id for r in self.test]}


def group_leakage(a: Iterable[SampleRecord], b: Iterable[SampleRecord]) -> list[str]:
    """Group ids shared by two collections of records.

    The whole point of grouping: a train/test pair that shares a group is not a
    held-out set, it is a re-run.
    """
    left = {r.group_id for r in a}
    right = {r.group_id for r in b}
    return sorted(left & right)


def split_by_group(records: Sequence[SampleRecord], *, test_frac: float = 0.3,
                   seed: int = 0) -> GroupSplit:
    """Partition by ``group_id``, so every frame of a drop lands on one side.

    Deterministic: the same records and seed give the same split on any machine,
    because the groups are sorted before the shuffle.
    """
    items = list(records)
    if not 0.0 <= float(test_frac) < 1.0:
        raise ManifestError(f'test_frac must be in [0, 1), got {test_frac!r}')
    by_group: dict[str, list[SampleRecord]] = {}
    for r in items:
        by_group.setdefault(r.group_id, []).append(r)

    notes: list[str] = []
    group_ids = sorted(by_group)
    rng = random.Random(seed)
    shuffled = list(group_ids)
    rng.shuffle(shuffled)

    target = int(round(float(test_frac) * len(items)))
    if float(test_frac) == 0.0:
        target = 0
    test_groups: list[str] = []
    counted = 0
    for gid in shuffled:
        if counted >= target or len(test_groups) >= len(group_ids) - 1:
            break
        test_groups.append(gid)
        counted += len(by_group[gid])
    if len(group_ids) == 1 and test_frac > 0.0:
        notes.append('only one group is present, so the test side is empty; '
                     'one drop cannot be both fitted and validated')

    test_set = set(test_groups)
    train = tuple(r for r in items if r.group_id not in test_set)
    test = tuple(r for r in items if r.group_id in test_set)
    split = GroupSplit(
        train=train, test=test,
        test_groups=tuple(sorted(test_set)),
        train_groups=tuple(sorted(set(group_ids) - test_set)),
        test_frac=float(test_frac), seed=int(seed), notes=tuple(notes))
    leaked = split.leakage()
    if leaked:  # pragma: no cover - a failure here is a bug in this function
        raise ManifestError(f'group split leaked {leaked}')
    return split


# ------------------------------------------------------------------- manifest
@dataclass
class SampleManifest:
    """A parsed, validated collection of records plus the root they resolve in."""

    records: tuple[SampleRecord, ...] = ()
    source: str = ''
    data_root: str | None = None
    warnings: list[str] = field(default_factory=list)

    # -- construction
    @classmethod
    def from_dict(cls, obj: Mapping[str, Any] | Sequence[Mapping[str, Any]], *,
                  source: str = 'dict', data_root: str | Path | None = None
                  ) -> SampleManifest:
        if isinstance(obj, Mapping):
            raw = obj.get('samples')
            if raw is None:
                raise ManifestError(
                    "a manifest mapping must carry a 'samples' list; accepted "
                    "shapes are {'samples': [...]} or a bare list of records")
            if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
                raise ManifestError(f"'samples' must be a list, got {type(raw).__name__}")
        elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
            raw = obj
        else:
            raise ManifestError(
                f'expected a manifest mapping or a list of records, '
                f'got {type(obj).__name__}')

        problems: list[str] = []
        records: list[SampleRecord] = []
        for i, item in enumerate(raw):
            try:
                records.append(SampleRecord.from_dict(item, index=i))
            except ManifestError as exc:
                problems.append(str(exc))
        if not raw:
            problems.append('the manifest contains no records; an empty manifest is '
                            'almost always a path typo rather than an empty dataset')
        if problems:
            raise ManifestError(
                'manifest could not be parsed:\n  - ' + '\n  - '.join(problems))

        manifest = cls(records=tuple(records), source=source,
                       data_root=None if data_root is None else str(data_root))
        manifest.warnings.extend(_validate_records(records))
        return manifest

    @classmethod
    def from_json(cls, path: str | Path, *,
                  data_root: str | Path | None = None) -> SampleManifest:
        """Load a manifest file.

        Relative record paths default to the manifest's *own* directory, which is
        the convention every other tool uses and -- unlike the working directory
        -- cannot change under the run.
        """
        p = Path(path)
        obj = json.loads(p.read_text(encoding='utf-8'))
        root = Path(data_root) if data_root is not None else p.parent
        return cls.from_dict(obj, source=str(p), data_root=root)

    # -- views
    @property
    def groups(self) -> tuple[str, ...]:
        return tuple(sorted({r.group_id for r in self.records}))

    @property
    def methods(self) -> tuple[str, ...]:
        return tuple(sorted({r.method for r in self.records}))

    def select(self, *, method: str | None = None, group_id: str | None = None,
               status: str | None = None, labelled_only: bool = False
               ) -> list[SampleRecord]:
        out = []
        for r in self.records:
            if method is not None and r.method != method:
                continue
            if group_id is not None and r.group_id != group_id:
                continue
            if status is not None and r.status != status:
                continue
            if labelled_only and r.status != RECORD_LABELLED:
                continue
            out.append(r)
        return out

    def split(self, *, test_frac: float = 0.3, seed: int = 0) -> GroupSplit:
        return split_by_group(self.records, test_frac=test_frac, seed=seed)

    def to_dict(self) -> dict:
        return {'source': self.source, 'data_root': self.data_root,
                'warnings': list(self.warnings),
                'n_records': len(self.records),
                'groups': list(self.groups), 'methods': list(self.methods),
                'samples': [r.to_dict() for r in self.records]}

    def report(self) -> str:
        lines = [f'manifest {self.source or "(dict)"}: {len(self.records)} records, '
                 f'{len(self.groups)} groups, methods {list(self.methods)}']
        if self.data_root:
            lines.append(f'  data_root: {self.data_root}')
        lines.extend(f'  warning: {w}' for w in self.warnings)
        return '\n'.join(lines)


def _validate_records(records: Sequence[SampleRecord]) -> list[str]:
    """Cross-record checks. Raises on the ones that invalidate the split."""
    problems: list[str] = []
    seen_ids: dict[str, int] = {}
    seen_frames: dict[tuple[str, int], str] = {}
    path_group: dict[str, str] = {}
    group_method: dict[str, str] = {}

    for r in records:
        if r.sample_id in seen_ids:
            problems.append(f'sample_id {r.sample_id!r} appears more than once; '
                            f'sample_id must identify one record')
        seen_ids[r.sample_id] = seen_ids.get(r.sample_id, 0) + 1

        if r.frame_index is not None:
            key = (r.group_id, r.frame_index)
            if key in seen_frames:
                problems.append(
                    f'{r.group_id!r} frame {r.frame_index} appears as both '
                    f'{seen_frames[key]!r} and {r.sample_id!r}; a frame index that '
                    f'is not unique inside its group is a leak waiting to happen')
            seen_frames[key] = r.sample_id

        previous_group = path_group.get(r.path)
        if previous_group is not None and previous_group != r.group_id:
            problems.append(
                f'{r.path!r} is listed under two groups ({previous_group!r} and '
                f'{r.group_id!r}); the same file cannot belong to two physical '
                f'units, and treating it as two would leak it across the split')
        path_group.setdefault(r.path, r.group_id)

        previous_method = group_method.get(r.group_id)
        if previous_method is not None and previous_method != r.method:
            problems.append(
                f'group {r.group_id!r} mixes methods ({previous_method!r} and '
                f'{r.method!r}); a group is one physical unit, so it has one method, '
                f'otherwise the split cannot separate the two')
        group_method.setdefault(r.group_id, r.method)

    if problems:
        raise ManifestError('manifest is inconsistent:\n  - ' + '\n  - '.join(problems))

    warnings: list[str] = []
    unlabelled = sum(1 for r in records if r.status != RECORD_LABELLED)
    if unlabelled:
        warnings.append(
            f'{unlabelled} of {len(records)} records are not labelled; they can be '
            f'run, but no accuracy figure may be computed from them')
    return warnings


def load_manifest(path: str | Path, *,
                  data_root: str | Path | None = None) -> SampleManifest:
    """Convenience wrapper for :meth:`SampleManifest.from_json`."""
    return SampleManifest.from_json(path, data_root=data_root)
