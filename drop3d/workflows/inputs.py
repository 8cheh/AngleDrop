"""Stage 1: turn *whatever the caller has* into canonical arrays and parameters.

Two concerns, one file, because both are "the caller's numbers are not yet the
pipeline's numbers":

**Images.**  A frame may arrive as a path or as an array.  Paths are read through
a small, explicit registry so the package keeps its narrow dependency set: ``.npy``
always works, and raster formats work when Pillow happens to be installed (it is
an extra, not a runtime requirement).  A format nobody can read is an
``InputError`` naming the formats that *are* readable and how to register
another one -- not a silent ``None``.

**Physical parameters.**  The parameters decide the answer (a gamma is
$\\Delta\rho g R^2 / \beta$, so a wrong density contrast is a wrong surface
tension), and the classic failure is a unit that never got written down.  This
module therefore accepts only aliases that carry their unit in the name
(``delta_rho_g_cm3``, ``px_size_um``, ...), converts them to one canonical unit,
records where each value came from, and *refuses* a unit-less alias such as
``delta_rho`` or ``volume`` with a message listing the accepted spellings.
Refusing is the point: guessing the unit is a silent factor of 1000, and no
downstream validity check can detect it.

Missing values are not an error here.  "I do not have a pixel scale" is a normal
state of the data, and it becomes a ``not_ready`` diagnostic in the workflow that
needs it -- which is why this module distinguishes *absent* (fine) from
*contradictory* (refused).
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from drop3d.workflows.manifest import (
    GeometryHints,
    ManifestError,
    PhysicalMetadata,
    SampleRecord,
)

__all__ = [
    'DEFAULT_GRAVITY_M_S2', 'ImageData', 'InputError', 'PhysicalParameters',
    'image_loaders', 'load_image', 'register_image_loader',
]

#: CODATA standard gravity, used only when a record does not state one.
DEFAULT_GRAVITY_M_S2 = 9.80665


class InputError(ValueError):
    """An input cannot be turned into a canonical, unambiguous value."""


# ---------------------------------------------------------------------- images
#: suffix (lower case, with dot) -> reader taking ``(path) -> ndarray``
_IMAGE_LOADERS: dict[str, Callable[[Path], np.ndarray]] = {}


def _read_npy(path: Path) -> np.ndarray:
    return np.asarray(np.load(path))


def _read_raster(path: Path) -> np.ndarray:
    """Read a raster through Pillow, which this package does not depend on."""
    try:  # pragma: no cover - depends on the environment, exercised via a stub
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise InputError(
            f'reading {path.suffix or "this format"} requires Pillow, which is not '
            f'a runtime dependency of this package (it lives in the [gui] extra). '
            f'Use a .npy array, pass the image as a numpy array, or register a '
            f'reader with register_image_loader().') from exc
    with Image.open(path) as handle:
        return np.asarray(handle.convert('L'), dtype=float)


_IMAGE_LOADERS['.npy'] = _read_npy
for _suffix in ('.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp', '.pgm'):
    _IMAGE_LOADERS[_suffix] = _read_raster


def image_loaders() -> dict[str, Callable[[Path], np.ndarray]]:
    """A copy of the suffix -> reader registry, so callers can inspect it."""
    return dict(_IMAGE_LOADERS)


def register_image_loader(suffix: str, reader: Callable[[Path], np.ndarray]) -> None:
    """Add a reader for ``suffix`` (e.g. ``'.raw'``) without touching this module."""
    key = suffix.lower()
    if not key.startswith('.'):
        raise InputError(f'a loader suffix must start with a dot, got {suffix!r}')
    if not callable(reader):
        raise InputError(f'the reader for {suffix!r} must be callable')
    _IMAGE_LOADERS[key] = reader


@dataclass(frozen=True)
class ImageData:
    """A frame plus the provenance of how it was read."""

    array: np.ndarray
    path: str | None = None
    loader: str = 'array'

    def __post_init__(self) -> None:
        if not isinstance(self.array, np.ndarray):
            raise InputError(f'the image must be a numpy array, got '
                             f'{type(self.array).__name__}')
        if self.array.size == 0:
            raise InputError('the image array is empty')

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(n) for n in self.array.shape)

    def to_dict(self) -> dict:
        return {'path': self.path, 'loader': self.loader, 'shape': list(self.shape),
                'dtype': str(self.array.dtype)}


def load_image(path: str | Path | np.ndarray, *,
               loader: Callable[[Path], np.ndarray] | None = None) -> ImageData:
    """Read a frame from a path, or wrap one that is already an array.

    The working directory is never used to find the file: ``path`` must either be
    absolute or relative to something the caller already resolved (records go
    through :func:`drop3d.workflows.manifest.SampleRecord.resolve_path` first).
    """
    if isinstance(path, np.ndarray):
        return ImageData(array=path, loader='array')
    p = Path(path)
    if not p.exists():
        raise InputError(
            f'image file not found: {p} (checked {p.absolute()}); note that a '
            f'relative path is resolved by the caller, never against the working '
            f'directory')
    if p.is_dir():
        raise InputError(f'{p} is a directory, not an image file')
    reader = loader if loader is not None else _IMAGE_LOADERS.get(p.suffix.lower())
    if reader is None:
        known = sorted(_IMAGE_LOADERS)
        raise InputError(
            f'no reader for {p.suffix or "a file with no suffix"!r}; readable '
            f'suffixes are {known}. Register one with register_image_loader(), or '
            f'pass the frame as a numpy array.')
    array = np.asarray(reader(p))
    return ImageData(array=array, path=str(p),
                     loader=getattr(reader, '__name__', repr(reader)))


# ------------------------------------------------------------------ parameters
#: canonical field -> ``(alias, factor)``: ``canonical = value * factor``.
#:
#: Every alias spells out its unit.  Unit-less spellings are listed separately in
#: :data:`_UNIT_LESS_ALIASES` and refused, because the whole point of the table is
#: that a value without a unit is not a value yet.
_ALIASES: dict[str, tuple[str, float]] = {
    # density contrast, kg/m^3
    'delta_rho_kg_m3': ('delta_rho_kg_m3', 1.0),
    'delta_rho_g_cm3': ('delta_rho_kg_m3', 1000.0),
    'density_difference_kg_m3': ('delta_rho_kg_m3', 1.0),
    'density_difference_g_cm3': ('delta_rho_kg_m3', 1000.0),
    # pixel scale -> mm per pixel
    'px_size_mm': ('px_size_mm', 1.0),
    'px_size_um': ('px_size_mm', 1e-3),
    'scale_um_per_px': ('px_size_mm', 1e-3),
    'pixel_size_mm': ('px_size_mm', 1.0),
    # need -> mm
    'needle_diameter_mm': ('needle_diameter_mm', 1.0),
    'needle_diameter_um': ('needle_diameter_mm', 1e-3),
    'needle_outer_diameter_mm': ('needle_diameter_mm', 1.0),
    # volume -> m^3
    'volume_m3': ('volume_m3', 1.0),
    'volume_uL': ('volume_m3', 1e-9),
    'volume_ul': ('volume_m3', 1e-9),
    'volume_mm3': ('volume_m3', 1e-9),
    # scalars
    'gravity_m_s2': ('gravity_m_s2', 1.0),
    'temperature_c': ('temperature_c', 1.0),
    'inner_phase': ('inner_phase', 1.0),
    'outer_phase': ('outer_phase', 1.0),
    'reference_gamma_mN_m': ('reference_gamma_mN_m', 1.0),
    'reference_theta_deg': ('reference_theta_deg', 1.0),
}

#: Reciprocals: ``canonical = factor / value``.  A resolution is naturally stated
#: the other way round (px/mm), and inverting it here is safer than hoping the
#: caller did.
_INVERSE_ALIASES: dict[str, tuple[str, float]] = {
    'px_per_mm': ('px_size_mm', 1.0),
    'pixels_per_mm': ('px_size_mm', 1.0),
}

#: Refused spellings: correct-looking keys that cannot be interpreted.
_UNIT_LESS_ALIASES: dict[str, str] = {
    'delta_rho': 'delta_rho_kg_m3 or delta_rho_g_cm3',
    'rho_diff': 'delta_rho_kg_m3 or delta_rho_g_cm3',
    'density_difference': 'density_difference_kg_m3 or density_difference_g_cm3',
    'px_size': 'px_size_mm or px_size_um',
    'pixel_size': 'px_size_mm or px_size_um',
    'scale': 'px_size_mm, px_size_um or px_per_mm',
    'needle_diameter': 'needle_diameter_mm or needle_diameter_um',
    'volume': 'volume_m3, volume_uL or volume_mm3',
    'gravity': 'gravity_m_s2',
    'temperature': 'temperature_c',
}

_CANONICAL_UNITS: dict[str, str] = {
    'delta_rho_kg_m3': 'kg/m^3', 'px_size_mm': 'mm', 'needle_diameter_mm': 'mm',
    'volume_m3': 'm^3', 'gravity_m_s2': 'm/s^2', 'temperature_c': 'degC',
    'inner_phase': '-', 'outer_phase': '-', 'reference_gamma_mN_m': 'mN/m',
    'reference_theta_deg': 'deg',
}


@dataclass(frozen=True)
class PhysicalParameters:
    """Calibration and phase properties in one canonical unit system.

    ``sources`` records which spelling supplied each value, so a surprising gamma
    can be traced to ``delta_rho_g_cm3`` instead of being argued about.
    """

    delta_rho_kg_m3: float | None = None
    px_size_mm: float | None = None
    needle_diameter_mm: float | None = None
    volume_m3: float | None = None
    gravity_m_s2: float | None = None
    temperature_c: float | None = None
    inner_phase: str | None = None
    outer_phase: str | None = None
    reference_gamma_mN_m: float | None = None
    reference_theta_deg: float | None = None
    sources: Mapping[str, str] = field(default_factory=dict)
    ignored_keys: tuple[str, ...] = ()

    # -- construction
    @classmethod
    def from_metadata(cls, metadata: PhysicalMetadata) -> PhysicalParameters:
        """Read the typed fields first, then the unit-carrying aliases."""
        values: dict[str, Any] = {}
        sources: dict[str, str] = {}
        for name in ('delta_rho_kg_m3', 'px_size_mm', 'needle_diameter_mm',
                     'volume_m3', 'gravity_m_s2', 'temperature_c', 'inner_phase',
                     'outer_phase', 'reference_gamma_mN_m', 'reference_theta_deg'):
            value = getattr(metadata, name)
            if value is not None:
                values[name] = value
                sources[name] = f'metadata.{name}'

        problems: list[str] = []
        for key, raw in metadata.extra.items():
            if key in _UNIT_LESS_ALIASES:
                problems.append(
                    f'metadata key {key!r} carries no unit; use '
                    f'{_UNIT_LESS_ALIASES[key]}')
                continue
            if key in _INVERSE_ALIASES:
                target, factor = _INVERSE_ALIASES[key]
                if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                    problems.append(f'metadata key {key!r} must be a number, got {raw!r}')
                    continue
                if float(raw) == 0.0:
                    problems.append(f'metadata key {key!r} is 0, which cannot be inverted')
                    continue
                value = factor / float(raw)
            elif key in _ALIASES:
                target, factor = _ALIASES[key]
                if not isinstance(raw, (int, float)) or isinstance(raw, bool):
                    problems.append(f'metadata key {key!r} must be a number, got {raw!r}')
                    continue
                value = float(raw) * factor
            else:
                continue
            if target in values and not _close(values[target], value):
                problems.append(
                    f'{key!r} ({value!r}) contradicts {sources[target]} '
                    f'({values[target]!r}); resolving that by picking one is worse '
                    f'than refusing')
                continue
            values[target] = value
            sources[target] = key

        if problems:
            raise InputError('; '.join(problems))

        ignored = tuple(sorted(k for k in metadata.extra
                               if k not in _ALIASES and k not in _INVERSE_ALIASES
                               and k not in _UNIT_LESS_ALIASES))
        return cls(sources={k: v for k, v in sources.items()}, ignored_keys=ignored,
                   **values)

    @classmethod
    def from_record(cls, record: SampleRecord) -> PhysicalParameters:
        return cls.from_metadata(record.metadata)

    # -- views
    def missing(self, names: Sequence[str]) -> list[str]:
        """Which of ``names`` (canonical field names) are absent."""
        return [n for n in names if getattr(self, n, None) is None]

    def describe(self, names: Sequence[str] | None = None) -> dict:
        """Canonical values with their units, for reports and diagnostics."""
        keys = list(names) if names is not None else list(_CANONICAL_UNITS)
        return {k: {'value': getattr(self, k, None), 'unit': _CANONICAL_UNITS[k],
                    'source': self.sources.get(k)} for k in keys}

    def to_dict(self) -> dict:
        out = {k: getattr(self, k) for k in _CANONICAL_UNITS}
        out['units'] = dict(_CANONICAL_UNITS)
        out['sources'] = dict(self.sources)
        out['ignored_keys'] = list(self.ignored_keys)
        return out


def _close(a: Any, b: Any) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)), abs(float(b)))


# ---------------------------------------------------------------- record glue
def geometry_hints(record: SampleRecord) -> GeometryHints:
    """The record's geometry hints, as a named accessor for readability."""
    return record.geometry


def resolved_record_path(record: SampleRecord,
                         data_root: str | Path | None = None) -> str:
    """``record.resolve_path`` with the manifest's own error contract."""
    try:
        return record.resolve_path(data_root)
    except ManifestError as exc:
        raise InputError(str(exc)) from exc


def read_points_json(path: str | Path) -> np.ndarray:
    """Load an ``(N, 2)`` contour from a JSON array or ``{"points": [...]}``."""
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(obj, Mapping):
        for key in ('points', 'contour', 'profile'):
            if key in obj:
                obj = obj[key]
                break
        else:
            raise InputError(f'{path}: a point mapping must carry one of '
                             f"'points', 'contour' or 'profile'")
    try:
        return np.asarray(obj, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError(f'{path}: points must be numeric, got {obj!r}') from exc


def read_points_csv(path: str | Path, *, delimiter: str = ',') -> np.ndarray:
    """Load an ``(N, 2)`` contour from a delimited text file (header optional)."""
    text = Path(path).read_text(encoding='utf-8')
    rows: list[list[float]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        parts = [p for p in stripped.replace('\t', delimiter).split(delimiter) if p.strip()]
        try:
            values = [float(p) for p in parts]
        except ValueError:
            if not rows:  # a header row is the only tolerated non-numeric line
                continue
            raise InputError(f'{path}:{lineno}: cannot read {stripped!r} as numbers') from None
        if len(values) != 2:
            raise InputError(f'{path}:{lineno}: expected 2 columns, got {len(values)}')
        rows.append(values)
    if not rows:
        raise InputError(f'{path}: no point rows found')
    return np.asarray(rows, dtype=float)
