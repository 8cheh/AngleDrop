"""Stage 2 (geometry): frames, branches, and the near-contact band.

A contour is a list of points; an angle is a statement about two directions near
one point on a substrate.  Everything in between is this module:

* **The frame.**  ``drop3d.segmentation`` produces image pixels with ``y`` down;
  ``drop3d.fitting`` is written for ``(r, z)`` with ``z`` up from the substrate
  and ``r`` signed about the symmetry axis.  Mixing the two flips the sign of
  every angle, and a flipped angle is a plausible-looking number, so the
  conversion is one named function rather than an inline expression.

* **The branch.**  A meridian contour has a left and a right branch, and the
  contact angle of each is measured with its own tangent.  Splitting them is not
  cosmetic: ``angle_from_tangent`` needs to know which side it is looking at,
  because the mirror is what turns a signed ``atan2`` into an angle in
  ``(0, 180)``.

* **The band.**  The contact angle is a *local* property, so it is measured from
  the first few percent of the drop height above the substrate.  Too wide and a
  sessile drop's spherical cap is fitted where it has already flattened (the
  angle comes out wrong and smooth); too narrow and pixel noise dominates.  The
  width is therefore a parameter with a default, not a constant.

Nothing here reads the working directory, and nothing here needs a new
dependency: the image path goes through ``drop3d.segmentation``, which is
already the project's own segmenter.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from drop3d import segmentation
from drop3d.workflows.inputs import InputError, read_points_csv, read_points_json
from drop3d.workflows.manifest import FRAME_IMAGE_PX, FRAMES

__all__ = [
    'Branches', 'Contour', 'ContourError', 'arc_length', 'contour_from_image',
    'contour_from_path', 'contour_from_points', 'meridian_branches',
    'near_contact_band', 'tangent_direction', 'to_baseline_rz',
]


class ContourError(InputError):
    """A contour cannot be adapted into the geometry a method needs."""


@dataclass(frozen=True)
class Contour:
    """``(N, 2)`` points with the coordinate frame they are expressed in.

    ``frame`` is not decoration: ``image_px`` points have ``y`` increasing
    downwards, and treating them as ``(r, z)`` is a silently wrong answer.
    """

    points: np.ndarray
    frame: str = FRAME_IMAGE_PX
    source: str = 'points'
    meta: Mapping[str, Any] = field(default_factory=dict)
    min_points: int = 5

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ContourError(f'contour points must have shape (N, 2), got {pts.shape}')
        if pts.shape[0] < self.min_points:
            raise ContourError(
                f'a contour needs at least {self.min_points} points to define a '
                f'tangent, got {pts.shape[0]}')
        if not np.all(np.isfinite(pts)):
            raise ContourError('the contour contains non-finite coordinates')
        if self.frame not in FRAMES:
            raise ContourError(f'frame must be one of {FRAMES}, got {self.frame!r}')
        object.__setattr__(self, 'points', pts)

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def span(self) -> tuple[float, float]:
        """Bounding-box size in the contour's own frame."""
        lo, hi = self.points.min(axis=0), self.points.max(axis=0)
        return float(hi[0] - lo[0]), float(hi[1] - lo[1])

    def to_dict(self) -> dict:
        lo, hi = self.points.min(axis=0), self.points.max(axis=0)
        return {'n_points': self.n_points, 'frame': self.frame, 'source': self.source,
                'bbox_min': [float(v) for v in lo], 'bbox_max': [float(v) for v in hi],
                'span': list(self.span), 'meta': dict(self.meta)}


def contour_from_points(points: Any, *, frame: str = FRAME_IMAGE_PX,
                        source: str = 'points', meta: Mapping[str, Any] | None = None
                        ) -> Contour:
    """Wrap an ``(N, 2)`` array (or anything convertible to one)."""
    try:
        arr = np.asarray(points, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ContourError(f'contour points are not numeric: {exc}') from exc
    return Contour(points=arr, frame=frame, source=source, meta=dict(meta or {}))


def contour_from_path(path: str | Path, *, frame: str = FRAME_IMAGE_PX) -> Contour:
    """Read a contour from ``.json``, ``.npy`` or a delimited text file."""
    p = Path(path)
    if not p.exists():
        raise ContourError(f'contour file not found: {p} (checked {p.absolute()})')
    suffix = p.suffix.lower()
    if suffix == '.json':
        arr = read_points_json(p)
    elif suffix == '.npy':
        arr = np.asarray(np.load(p), dtype=float)
    elif suffix in ('.csv', '.txt', '.tsv'):
        arr = read_points_csv(p, delimiter='\t' if suffix == '.tsv' else ',')
    else:
        raise ContourError(
            f'no reader for {suffix or "a suffix-less file"!r}; write the contour as '
            f'.json ({{"points": [[x, y], ...]}}), .npy ((N, 2)) or .csv')
    return contour_from_points(arr, frame=frame, source=str(p))


def contour_from_image(image: np.ndarray, *, dark_drop: bool = True,
                       blur_sigma: float = 1.0, min_area_frac: float = 1e-4,
                       source: str = 'segment_drop') -> Contour:
    """Segment a frame and adapt its outline into a contour.

    The segmenter's own refusal (``SegmentationResult.error``) is turned into a
    :class:`ContourError` carrying its exact text, so a caller sees
    "the image is too small to contain a drop" rather than an empty array.
    """
    arr = np.asarray(image)
    seg = segmentation.segment_drop(arr, dark_drop=dark_drop, blur_sigma=blur_sigma,
                                    min_area_frac=min_area_frac)
    if seg.error:
        raise ContourError(f'segment_drop refused this frame: {seg.error}')
    raw = segmentation.extract_profile(arr, seg)
    pts = np.asarray(raw, dtype=float)
    if pts.ndim == 2 and pts.shape[0] == 2 and pts.shape[1] != 2:
        pts = pts.T  # extract_profile documents (2, N)
    meta = {'segmentation': {'ok': bool(seg.ok), 'axis_x': _opt_float(seg.axis_x),
                             'threshold': _opt_float(seg.threshold),
                             'mask_area': seg.mask_area,
                             'warnings': list(seg.warnings)}}
    return contour_from_points(pts, frame=FRAME_IMAGE_PX, source=source, meta=meta)


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


# ------------------------------------------------------------------- frames
def to_baseline_rz(contour: Contour, *, baseline: float = 0.0,
                   axis: float = 0.0) -> np.ndarray:
    """Re-express a contour as ``(r, z)`` with ``z`` measured up from the substrate.

    ``baseline``/``axis`` are in the contour's own frame: for ``image_px`` they are
    an ``x`` and a ``y`` pixel, for ``baseline_rz`` a ``z`` and an ``r``
    (which is why the ``baseline_rz`` default pair ``(0, 0)`` is the identity).
    """
    pts = contour.points
    if contour.frame == FRAME_IMAGE_PX:
        x, y = pts[:, 0], pts[:, 1]
        return np.column_stack([x - float(axis), float(baseline) - y])
    return np.column_stack([pts[:, 0] - float(axis), pts[:, 1] - float(baseline)])


@dataclass(frozen=True)
class Branches:
    """The two meridian branches of a contour, in ``(r, z)``, near-contact first.

    ``reversals_*`` counts how often ``dz`` changes sign along a branch.  A
    branch that is not monotone in ``z`` (an overhanging profile, or a contour
    that has been closed back on itself) makes a z-sorted band meaningless, so
    the count is kept and surfaces as a QC warning instead of being hidden.
    """

    left: np.ndarray
    right: np.ndarray
    axis_tol: float
    dropped_near_axis: int = 0
    reversals_left: int = 0
    reversals_right: int = 0

    @property
    def n_left(self) -> int:
        return int(self.left.shape[0])

    @property
    def n_right(self) -> int:
        return int(self.right.shape[0])

    def side(self, name: str) -> np.ndarray:
        if name == 'left':
            return self.left
        if name == 'right':
            return self.right
        raise ContourError(f"side must be 'left' or 'right', got {name!r}")

    def to_dict(self) -> dict:
        return {'n_left': self.n_left, 'n_right': self.n_right,
                'axis_tol': self.axis_tol, 'dropped_near_axis': self.dropped_near_axis,
                'reversals': {'left': self.reversals_left,
                              'right': self.reversals_right}}


def meridian_branches(contour: Contour, *, baseline: float = 0.0, axis: float = 0.0,
                      axis_tol: float | None = None) -> Branches:
    """Split a contour into left/right branches, each sorted by height.

    Points within ``axis_tol`` of the symmetry axis are dropped: they are the
    apex (or the top of a pendant drop), which belongs to neither branch.
    """
    rz = to_baseline_rz(contour, baseline=baseline, axis=axis)
    r = rz[:, 0]
    if axis_tol is None:
        axis_tol = 1e-9 * max(1.0, float(np.abs(r).max()))
    near_axis = np.abs(r) <= float(axis_tol)
    left, right = rz[r < -float(axis_tol)], rz[r > float(axis_tol)]
    if left.shape[0] < 2 and right.shape[0] < 2:
        raise ContourError(
            f'after removing {int(near_axis.sum())} points within {axis_tol:g} of the '
            f'axis at r={axis!r}, neither branch has 2 points; check the axis and '
            f'baseline hints against the contour')
    left = left[np.argsort(left[:, 1], kind='stable')]
    right = right[np.argsort(right[:, 1], kind='stable')]
    return Branches(left=left, right=right, axis_tol=float(axis_tol),
                    dropped_near_axis=int(near_axis.sum()),
                    reversals_left=_reversals(left), reversals_right=_reversals(right))


def _reversals(branch: np.ndarray) -> int:
    if branch.shape[0] < 3:
        return 0
    dz = np.diff(branch[:, 1])
    signs = np.sign(dz)
    signs = signs[signs != 0.0]
    if signs.size < 2:
        return 0
    return int(np.count_nonzero(np.diff(signs) != 0))


def near_contact_band(branch: np.ndarray, *, band_frac: float,
                      contact_z: float = 0.0,
                      min_points: int = 4) -> tuple[np.ndarray, dict]:
    """The points from the substrate up to ``band_frac`` of the drop height.

    Returns the band and the numbers that describe how it was chosen (so a
    suspicious angle can be traced to a band that was too wide, too narrow, or
    non-monotone).
    """
    if not 0.0 < float(band_frac) <= 1.0:
        raise ContourError(f'band_frac must be within (0, 1], got {band_frac!r}')
    if branch.shape[0] < min_points:
        raise ContourError(
            f'a branch needs at least {min_points} points to define a band, got '
            f'{branch.shape[0]}')
    z = branch[:, 1]
    z_top = float(z.max())
    height = z_top - float(contact_z)
    if height <= 0.0:
        raise ContourError(
            f'the branch does not rise above the substrate plane (z in '
            f'[{float(z.min()):g}, {z_top:g}], contact_z={contact_z:g}); the baseline '
            f'hint is probably wrong')
    z_cut = float(contact_z) + float(band_frac) * height
    keep = z <= z_cut
    band = branch[keep]
    info = {'band_frac': float(band_frac), 'z_contact': float(contact_z),
            'z_cut': z_cut, 'height': height, 'n_branch': int(branch.shape[0]),
            'n_band': int(band.shape[0]), 'monotone': bool(_reversals(band) == 0)}
    if band.shape[0] < min_points:
        raise ContourError(
            f'band_frac={band_frac:g} keeps {band.shape[0]} of {branch.shape[0]} '
            f'points, fewer than the {min_points} needed for a tangent; increase '
            f'band_frac or supply a denser contour')
    return band, info


# ------------------------------------------------------------------ tangents
def tangent_direction(band: np.ndarray) -> tuple[float, float]:
    """Total-least-squares tangent of a band, oriented with ``tz > 0``.

    Total least squares (the leading SVD direction) rather than
    ``np.polyfit(z, r, 1)``: near a hydrophobic contact the interface is close to
    vertical, and a fit that treats ``z`` as the independent variable is exactly
    where it is least reliable.
    """
    pts = np.asarray(band, dtype=float)
    centred = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    direction = vt[0]
    if direction[1] < 0.0:
        direction = -direction
    norm = float(np.hypot(direction[0], direction[1]))
    if not math.isfinite(norm) or norm <= 0.0:  # pragma: no cover - SVD of finite pts
        raise ContourError('the band is degenerate; its tangent is undefined')
    return float(direction[0] / norm), float(direction[1] / norm)


def tangent_at_contact(band: np.ndarray, *, max_points: int | None = None
                       ) -> tuple[float, float, int]:
    """Tangent of the *lowest* ``max_points`` of a band, plus how many were used.

    The lowest points are the ones that touch the substrate, so this is the
    tangent that defines the contact angle; using the whole band tilts the
    estimate towards the drop's curvature.
    """
    pts = np.asarray(band, dtype=float)
    if max_points is not None and 0 < max_points < pts.shape[0]:
        pts = pts[:max_points]
    tr, tz = tangent_direction(pts)
    return tr, tz, int(pts.shape[0])


def arc_length(points: np.ndarray) -> float:
    """Cumulative arc length of an ``(N, 2)`` polyline, for reporting."""
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] < 2:
        return 0.0
    return float(np.hypot(*np.diff(pts, axis=0).T).sum())
