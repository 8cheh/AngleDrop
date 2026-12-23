"""AngleDrop science blueprint — drop3d measurement endpoints (Flask).

Exposes the ``drop3d`` reconstruction / tensiometry / uncertainty / validity /
surface-energy / conformal / dynamics stack to the web UI as a set of JSON
endpoints plus an annotated preview image.

The JSON shape mirrors ``drop3d_desktop.desktop.serialize`` (flatten dataclasses
including computed properties, numpy -> python, NaN/Inf -> None) but is written
locally so the desktop package is not a runtime dependency of the server.
"""
from __future__ import annotations

import base64
import dataclasses
import datetime as dt
import math
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Blueprint, jsonify, request, send_from_directory

# --------------------------------------------------------------------------- #
# Path setup — identical to server.py so `drop3d` and the step dirs resolve.
# --------------------------------------------------------------------------- #
FROZEN = bool(getattr(sys, 'frozen', False))
if FROZEN:
    BASE_DIR = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    WEB_DIR = os.path.join(BASE_DIR, 'webui')
else:
    BASE_DIR = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    )
    WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'webui')

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

for _name in ('Pre-process', 'Sobel-lemma', 'baseline-lemma',
              'Y-L and other methods', 'UI and output'):
    _p = os.path.join(BASE_DIR, _name)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import drop3d                                   # noqa: E402, I001
import drop3d.surface_energy as se              # noqa: E402
from drop3d import conformal as _conformal      # noqa: E402
from drop3d import dynamics as _dynamics        # noqa: E402
from drop3d.workflows import fixtures as _fixtures    # noqa: E402
from drop3d.workflows import inputs as _inputs        # noqa: E402
from drop3d.workflows import runners as _runners      # noqa: E402
from drop3d.younglaplace import YoungLaplaceShape     # noqa: E402

try:                                            # preprocess is optional (super-res)
    import preprocess as pp                     # noqa: E402, I001
except Exception:                               # noqa: BLE001
    pp = None

science_bp = Blueprint('science', __name__)

# --------------------------------------------------------------------------- #
# JSON-safe serialisation
# --------------------------------------------------------------------------- #
def _clean_scalar(value):
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        value = value.item()
    elif isinstance(value, np.ndarray):
        return [_clean_scalar(v) for v in value.tolist()]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, (Path, dt.date, dt.datetime)):
        return str(value)
    return value


def _dataclass_to_dict(obj, depth, include_properties) -> dict[str, Any]:
    data = {
        f.name: to_jsonable(getattr(obj, f.name), depth + 1, include_properties)
        for f in dataclasses.fields(obj)
    }
    if include_properties:
        for name, attr in vars(type(obj)).items():
            if name.startswith('_') or name in data or not isinstance(attr, property):
                continue
            try:
                data[name] = to_jsonable(getattr(obj, name), depth + 1, include_properties)
            except Exception:                    # noqa: BLE001, S112
                continue
    return data


def to_jsonable(obj, _depth=0, include_properties=True) -> Any:
    """Recursively convert ``obj`` into something ``json`` accepts."""
    if _depth > 12:
        return None
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, (float, np.floating, np.integer, np.bool_)):
        return _clean_scalar(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _dataclass_to_dict(obj, _depth, include_properties)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, _depth + 1, include_properties)
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v, _depth + 1, include_properties) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist(), _depth + 1, include_properties)
    if isinstance(obj, (Path, dt.date, dt.datetime)):
        return str(obj)
    return f'<{type(obj).__name__} not serialisable>'


def round_floats(obj, digits=6) -> Any:
    """Round every float in a JSON-able tree."""
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: round_floats(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v, digits) for v in obj]
    return obj


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
LIQUID_DENSITY_PRESETS = {
    'water': {'density': 998.2, 'source': 'literature, 20 C'},
    'ethanol': {'density': 789.3, 'source': 'literature, 20 C'},
    'glycerol': {'density': 1261.3, 'source': 'literature, 20 C'},
    'ethylene_glycol': {'density': 1113.2, 'source': 'literature, 20 C'},
    'n_hexane': {'density': 659.4, 'source': 'literature, 20 C'},
    'diiodomethane': {'density': 3325.0, 'source': 'literature, 20 C'},
}

SCIENCE_MODULES = [
    'segmentation', 'tensiometry', 'validity', 'uncertainty', 'surface_energy',
    'conformal', 'dynamics', 'oscillation', 'hazards', 'tracking',
    'contact_angle', 'workflows',
]

SYNTHESISE_DEFAULTS = {
    'bond': 0.30, 'radius_px': 60.0, 'height': 320, 'width': 240,
    'noise': 3.0, 'illumination': 0.0, 'seed': 0,
}

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _as_float(value, name, default=None):
    if value is None or value == '':
        return default
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a number') from exc
    if not math.isfinite(v):
        raise ValueError(f'{name} must be finite')
    return v


def _require_positive(value, name):
    v = _as_float(value, name)
    if v is None:
        raise ValueError(f'{name} is required')
    if v <= 0:
        raise ValueError(f'{name} must be > 0')
    return v


def _uncertainty_component(payload, abs_key, frac_key, nominal):
    """Absolute value if given, else ``abs(nominal) * frac``, else 0.0."""
    v = _as_float(payload.get(abs_key), abs_key, None)
    if v is not None:
        return abs(v)
    f = _as_float(payload.get(frac_key), frac_key, None)
    if f is not None:
        return abs(float(nominal)) * abs(f)
    return 0.0


def _png_data_url(bgr):
    ok, buf = cv2.imencode('.png', bgr)
    if not ok:
        return ''
    return 'data:image/png;base64,' + base64.b64encode(buf.tobytes()).decode('ascii')


def _decode_gray(raw):
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)


def _json_payload():
    data = request.get_json(silent=True)
    if isinstance(data, dict):
        return data
    return {}


def _as_points(value, name='points'):
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be numeric') from exc
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f'{name} must have shape (N, 2)')
    if arr.shape[0] < 4:
        raise ValueError(f'{name} needs at least 4 points')
    if not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} contains non-finite coordinates')
    return arr


def _validity_text(report):
    if report is None:
        return ''
    verdict = getattr(report, 'verdict', '') or ''
    reason = getattr(report, 'reason', '') or ''
    if reason:
        return f'{verdict}: {reason}'
    return str(verdict)


# --------------------------------------------------------------------------- #
# Synthetic pendant image
# --------------------------------------------------------------------------- #
def _synthesise(params):
    bond = _as_float(params.get('bond'), 'bond', 0.30)
    radius_px = _as_float(params.get('radius_px'), 'radius_px', 60.0)
    height = int(_as_float(params.get('height'), 'height', 320))
    width = int(_as_float(params.get('width'), 'width', 240))
    noise = _as_float(params.get('noise'), 'noise', 3.0)
    illumination = _as_float(params.get('illumination'), 'illumination', 0.0)
    seed = int(_as_float(params.get('seed'), 'seed', 0))
    if bond <= 0:
        raise ValueError('bond must be > 0')
    if radius_px <= 0:
        raise ValueError('radius_px must be > 0')
    if height < 16 or width < 16:
        raise ValueError('height and width must be >= 16')
    out = drop3d.synthesise_drop_image(
        bond=bond, radius_px=radius_px, shape=(height, width),
        noise=noise, illumination=illumination, seed=seed,
    )
    # synthesise_drop_image returns a float64 frame; OpenCV colour ops,
    # imencode and segmentation all expect uint8.
    img = out.get('image')
    if isinstance(img, np.ndarray) and img.dtype != np.uint8:
        out['image'] = np.clip(img, 0.0, 255.0).astype(np.uint8)
    return out, width, height


# --------------------------------------------------------------------------- #
# Preview rendering
# --------------------------------------------------------------------------- #
def _render_preview(gray, pts=None, fit=None, ok=False):
    try:
        canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    except Exception:                            # noqa: BLE001
        return ''

    if pts is not None:
        try:
            xy = np.asarray(pts, dtype=float)
            if xy.ndim == 2 and xy.shape[0] == 2:
                h, w = canvas.shape[:2]
                for i in range(xy.shape[1]):
                    x, y = xy[0, i], xy[1, i]
                    if not (math.isfinite(x) and math.isfinite(y)):
                        continue
                    if 0 <= x < w and 0 <= y < h:
                        cv2.circle(canvas, (int(round(x)), int(round(y))), 1,
                                   (255, 255, 0), -1)
        except Exception:                        # noqa: BLE001, S110
            pass

    if fit is not None and getattr(fit, 'ok', False):
        try:
            bond = getattr(fit, 'bond', None)
            radius_px = getattr(fit, 'radius_px', None)
            apex_x = getattr(fit, 'apex_x', None)
            apex_y = getattr(fit, 'apex_y', None)
            rotation = getattr(fit, 'rotation_deg', 0.0) or 0.0
            if (bond is not None and radius_px is not None
                    and apex_x is not None and apex_y is not None
                    and radius_px > 0 and bond > 0):
                shape = YoungLaplaceShape(bond=float(bond))
                s = np.linspace(0.0, float(shape.s_max), 400)
                r, z, _ = shape.profile(s)
                w = math.radians(float(rotation))
                rot = np.array([[math.cos(w), -math.sin(w)],
                                [math.sin(w), math.cos(w)]])
                color = (0, 220, 0) if ok else (0, 165, 255)
                for sign in (1.0, -1.0):
                    local = np.stack([sign * float(radius_px) * r,
                                      -float(radius_px) * z])
                    model = rot @ local + np.array([[float(apex_x)],
                                                    [float(apex_y)]])
                    poly = np.round(model.T).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(canvas, [poly], False, color, 1, cv2.LINE_AA)
        except Exception:                        # noqa: BLE001, S110
            pass

    if fit is not None:
        try:
            apex_x = getattr(fit, 'apex_x', None)
            apex_y = getattr(fit, 'apex_y', None)
            if apex_x is not None and apex_y is not None:
                ax, ay = int(round(float(apex_x))), int(round(float(apex_y)))
                cv2.drawMarker(canvas, (ax, ay), (0, 0, 255),
                               cv2.MARKER_CROSS, 14, 1)
        except Exception:                        # noqa: BLE001, S110
            pass

    return _png_data_url(canvas)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@science_bp.route('/science')
def science_page():
    return send_from_directory(WEB_DIR, 'science.html')


@science_bp.route('/api/science/info')
def science_info():
    fsrcnn = []
    try:
        if os.path.isdir(MODELS_DIR):
            fsrcnn = sorted(f for f in os.listdir(MODELS_DIR) if f.endswith('.pb'))
    except Exception:                            # noqa: BLE001
        fsrcnn = []
    return jsonify({
        'ok': True,
        'drop3d_version': drop3d.__version__,
        'modules': list(SCIENCE_MODULES),
        'probe_liquids': {k: to_jsonable(v) for k, v in se.PROBE_LIQUIDS.items()},
        'density_presets': LIQUID_DENSITY_PRESETS,
        'gravity': drop3d.GRAVITY,
        'air_density': drop3d.AIR_DENSITY,
        'sr_engine': pp.sr_engine() if pp is not None else None,
        'sr_available': bool(pp.sr_available()) if pp is not None else False,
        'fsrcnn_models': fsrcnn,
        'dynamics_scenarios': list(drop3d.SCENARIOS),
    })


@science_bp.route('/api/science/pendant/sample', methods=['POST'])
def science_pendant_sample():
    payload = _json_payload()
    try:
        params = dict(SYNTHESISE_DEFAULTS)
        params.update({k: v for k, v in payload.items() if v is not None})
        out, width, height = _synthesise(params)
        gray = out['image']
        image = _png_data_url(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        return jsonify({
            'ok': True,
            'image': image,
            'truth': {
                'bond': float(out.get('bond', 0.0)),
                'radius_px': float(out.get('radius_px', 0.0)),
                'apex': to_jsonable(out.get('apex')),
            },
            'width': int(gray.shape[1]),
            'height': int(gray.shape[0]),
            'is_synthetic': True,
        })
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 400


def _pendant_inputs():
    """Parse pending-drop inputs from JSON or multipart form data.

    Returns (gray, params_dict, is_synthetic, filename).
    """
    if request.files:
        form = request.form.to_dict(flat=True)
        f = request.files.get('file') or request.files.get('image')
        raw = f.read() if f is not None else b''
        gray = _decode_gray(raw)
        if gray is None:
            raise ValueError('the uploaded file is not a readable image')
        return gray, form, False, (f.filename if f is not None else '')

    payload = _json_payload()
    if not payload:
        raise ValueError('no request payload supplied')

    if payload.get('synthetic'):
        params = dict(SYNTHESISE_DEFAULTS)
        params.update({k: v for k, v in payload.items() if v is not None})
        out, _w, _h = _synthesise(params)
        return out['image'], payload, True, 'synthetic'

    # raw base64 image upload (optional convenience)
    raw_b64 = payload.get('image') or payload.get('image_base64')
    if isinstance(raw_b64, str) and raw_b64:
        text = raw_b64.split(',', 1)[-1]
        try:
            raw = base64.b64decode(text)
        except Exception as exc:                 # noqa: BLE001
            raise ValueError(f'image payload is not valid base64: {exc}') from exc
        gray = _decode_gray(raw)
        if gray is None:
            raise ValueError('the supplied image data is not a readable image')
        return gray, payload, False, str(payload.get('filename', 'inline'))

    raise ValueError('supply a multipart file upload, synthetic:true, or an image payload')


@science_bp.route('/api/science/pendant', methods=['POST'])
def science_pendant():
    try:
        gray, params, is_synthetic, filename = _pendant_inputs()
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 400

    try:
        delta_rho = _require_positive(params.get('delta_rho'), 'delta_rho')
        gravity = _as_float(params.get('gravity_m_s2'), 'gravity_m_s2',
                            drop3d.GRAVITY)
        if gravity is None or gravity <= 0:
            raise ValueError('gravity_m_s2 must be > 0')
        if not math.isfinite(gravity):
            raise ValueError('gravity_m_s2 must be finite')

        needle_mm = _as_float(params.get('needle_diameter_mm'),
                              'needle_diameter_mm', None)
        if needle_mm is not None and needle_mm <= 0:
            raise ValueError('needle_diameter_mm must be > 0')

        px_mm = None
        calibration = {'source': None, 'px_size_mm': None,
                       'needle_diameter_mm': needle_mm, 'needle_px': None}
        raw_px = _as_float(params.get('px_size_mm'), 'px_size_mm', None)
        if raw_px is not None:
            if raw_px <= 0:
                raise ValueError('px_size_mm must be > 0')
            px_mm = float(raw_px)
            calibration['px_size_mm'] = px_mm
            calibration['source'] = 'px_size_mm'
        else:
            needle_px = _as_float(params.get('needle_px'), 'needle_px', None)
            if needle_mm is not None and needle_px is not None:
                if needle_px <= 0:
                    raise ValueError('needle_px must be > 0')
                px_mm = float(drop3d.pixel_scale_from_needle(needle_mm, needle_px))
                calibration['px_size_mm'] = px_mm
                calibration['needle_px'] = float(needle_px)
                calibration['source'] = 'needle'
            else:
                raise ValueError(
                    'spatial calibration is required: supply px_size_mm, or '
                    'needle_diameter_mm together with needle_px (the needle '
                    'diameter in pixels)'
                )

        volume_m3 = _as_float(params.get('volume_m3'), 'volume_m3', None)
        if volume_m3 is not None and volume_m3 <= 0:
            raise ValueError('volume_m3 must be > 0')
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 400

    width = int(gray.shape[1])
    height = int(gray.shape[0])

    try:
        seg = drop3d.segment_drop(gray)
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 422

    if not seg.ok:
        return jsonify({
            'ok': False,
            'error': seg.error or 'segmentation failed',
            'gamma_mN_m': None,
            'uncertainty': None,
            'preview': _render_preview(gray, None, None, False),
            'image_size': [width, height],
            'is_synthetic': bool(is_synthetic),
            'calibration': calibration,
            'segmentation': round_floats(to_jsonable(seg)),
            'fit': None,
            'validity': None,
            'validity_text': '',
            'error_codes': [],
            'reliability_class': None,
        })

    try:
        profile = drop3d.extract_profile(gray, seg)
        fit = drop3d.young_laplace_fit(profile)
        report = drop3d.assess(
            profile, fit,
            px_size_mm=px_mm,
            delta_rho=delta_rho,
            needle_diameter_mm=needle_mm,
            volume_m3=volume_m3,
            gravity=gravity,
        )
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 422

    ok = bool(getattr(fit, 'ok', False) and getattr(report, 'ok', False))

    gamma = None
    uncertainty = None
    error = None
    if ok:
        gamma = float(drop3d.surface_tension(
            delta_rho, fit.radius_px, px_mm, fit.bond, gravity
        ))
        u_delta_rho = _uncertainty_component(
            params, 'u_delta_rho', 'u_delta_rho_frac', delta_rho)
        u_radius = _uncertainty_component(
            params, 'u_radius_px', 'u_radius_frac', fit.radius_px)
        u_px = _uncertainty_component(
            params, 'u_px_size_mm', 'u_px_size_frac', px_mm)
        u_bond = _uncertainty_component(
            params, 'u_bond', 'u_bond_frac', fit.bond)
        u_gravity = _uncertainty_component(
            params, 'u_gravity_m_s2', 'u_gravity_frac', gravity)
        gum, mc = drop3d.validated_surface_tension_uncertainty(
            delta_rho, fit.radius_px, px_mm, fit.bond,
            u_delta_rho=u_delta_rho,
            u_radius_px=u_radius,
            u_px_size_mm=u_px,
            u_bond=u_bond,
            gravity=gravity,
            u_gravity=u_gravity,
        )
        gum_json = to_jsonable(gum)
        mc_json = to_jsonable(mc)
        gum_refused = gum_json.get('lo') is None
        uncertainty = {
            **gum_json,
            'gum': gum_json,
            'monte_carlo': mc_json,
            'gum_interval_refused': bool(gum_refused),
            'reported_interval': {
                'lo': mc_json.get('lo') if gum_refused else gum_json.get('lo'),
                'hi': mc_json.get('hi') if gum_refused else gum_json.get('hi'),
                'source': 'monte_carlo' if gum_refused else 'gum',
            },
        }
    else:
        error = (getattr(report, 'reason', None)
                 or getattr(fit, 'error', None)
                 or 'the fit or validity gate rejected this measurement')

    preview = _render_preview(
        gray, profile if ok else None, fit, ok)

    payload = {
        'ok': ok,
        'error': error,
        'gamma_mN_m': gamma,
        'uncertainty': round_floats(uncertainty) if uncertainty is not None else None,
        'preview': preview,
        'image_size': [width, height],
        'is_synthetic': bool(is_synthetic),
        'calibration': calibration,
        'segmentation': round_floats(to_jsonable(seg)),
        'fit': round_floats(to_jsonable(fit)),
        'validity': round_floats(to_jsonable(report)),
        'validity_text': _validity_text(report),
        'error_codes': list(getattr(report, 'error_codes', []) or []),
        'reliability_class': getattr(report, 'reliability_class', None),
    }
    return jsonify(payload)


@science_bp.route('/api/science/sfe', methods=['POST'])
def science_sfe():
    payload = _json_payload()
    try:
        angles = payload.get('angles')
        liquids = payload.get('liquids')
        if not isinstance(angles, list) or not isinstance(liquids, list):
            raise ValueError('angles and liquids must both be lists')
        if len(angles) != len(liquids):
            raise ValueError(
                f'angles ({len(angles)}) and liquids ({len(liquids)}) must have '
                'the same length')
        if len(angles) < 2:
            raise ValueError('at least two probe liquids are required')
        theta = []
        for i, a in enumerate(angles):
            v = _as_float(a, f'angles[{i}]')
            if v is None:
                raise ValueError(f'angles[{i}] is missing')
            if not (0.0 < v < 180.0):
                raise ValueError(f'angles[{i}]={v} is outside (0, 180) degrees')
            theta.append(v)

        models = se.compare_models(theta, liquids)
        resolved = se._resolve(liquids)          # type: ignore[attr-defined]
        has_apolar = any(liq.is_apolar for liq in resolved)
        has_polar = any(not liq.is_apolar for liq in resolved)
        recommended = se.recommend(has_apolar, has_polar, len(theta))
        return jsonify({
            'ok': True,
            'models': round_floats(to_jsonable(models)),
            'spread': round_floats(to_jsonable(models.get('_spread'))),
            'recommended': recommended,
        })
    except KeyError as exc:
        return jsonify({'ok': False, 'error': str(exc.args[0] if exc.args else exc)}), 400
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 400


@science_bp.route('/api/science/contact-qc', methods=['POST'])
def science_contact_qc():
    payload = _json_payload()
    try:
        frame = str(payload.get('frame') or 'image_px')
        method = str(payload.get('method') or 'circle')
        band_frac = _as_float(payload.get('band_frac'), 'band_frac', None)
        if band_frac is not None and not (0.0 < band_frac <= 1.0):
            raise ValueError('band_frac must be in (0, 1]')

        if payload.get('synthetic'):
            fixture_keys = ('contact_angle_deg', 'radius_px', 'frame', 'axis_x',
                            'baseline_y', 'band_frac', 'n_per_branch',
                            'noise_px', 'seed')
            kwargs = {k: payload[k] for k in fixture_keys if payload.get(k) is not None}
            fixture = _fixtures.sessile_fixture(**kwargs)
            points = fixture.points
            geom = fixture.geometry
            frame = geom.frame or frame
            axis = geom.axis
            baseline = geom.baseline
            if band_frac is None and geom.band_frac is not None:
                band_frac = float(geom.band_frac)
            sample_id = 'synthetic_sessile'
        else:
            points = _as_points(payload.get('points'), 'points')
            baseline = _as_float(payload.get('baseline_y'),
                                 'baseline_y',
                                 _as_float(payload.get('baseline'), 'baseline', None))
            axis = _as_float(payload.get('axis_x'),
                             'axis_x',
                             _as_float(payload.get('axis'), 'axis', None))
            if baseline is None or axis is None:
                raise ValueError(
                    'baseline_y/baseline and axis_x/axis are required for an '
                    'explicit contour')
            sample_id = str(payload.get('sample_id') or 'inline_contour')

        geometry = _inputs.GeometryHints(
            frame=frame, baseline=baseline, axis=axis, band_frac=band_frac)
        record = _inputs.SampleRecord(
            sample_id=sample_id,
            group_id=str(payload.get('group_id') or 'inline'),
            method=str(payload.get('record_method') or 'contact_angle'),
            path=str(payload.get('path') or 'inline'),
            metadata=_inputs.PhysicalMetadata(),
            geometry=geometry,
        )
        run = _runners.run_contact_angle(
            record, points, method=method, band_frac=band_frac)
        return jsonify({
            'ok': True,
            'status': run.status,
            'reason': run.reason,
            'workflow': round_floats(to_jsonable(run.to_dict())),
        })
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 400


@science_bp.route('/api/science/uncertainty', methods=['POST'])
def science_uncertainty():
    payload = _json_payload()
    try:
        delta_rho = _require_positive(payload.get('delta_rho'), 'delta_rho')
        radius_px = _require_positive(payload.get('radius_px'), 'radius_px')
        px_mm = _require_positive(payload.get('px_size_mm'), 'px_size_mm')
        bond = _as_float(payload.get('bond'), 'bond')
        if bond is None:
            raise ValueError('bond is required')
        if bond <= 0:
            raise ValueError('bond must be > 0')
        gravity = _as_float(payload.get('gravity_m_s2'),
                            'gravity_m_s2', drop3d.GRAVITY)
        if gravity is None or gravity <= 0:
            raise ValueError('gravity_m_s2 must be > 0')

        u_delta_rho = _uncertainty_component(
            payload, 'u_delta_rho', 'u_delta_rho_frac', delta_rho)
        u_radius = _uncertainty_component(
            payload, 'u_radius_px', 'u_radius_frac', radius_px)
        u_px = _uncertainty_component(
            payload, 'u_px_size_mm', 'u_px_size_frac', px_mm)
        u_bond = _uncertainty_component(
            payload, 'u_bond', 'u_bond_frac', bond)
        u_gravity = _uncertainty_component(
            payload, 'u_gravity_m_s2', 'u_gravity_frac', gravity)
        k = _as_float(payload.get('k'), 'k', 2.0)
        if k is None or k <= 0:
            raise ValueError('k must be > 0')

        want_mc = bool(payload.get('monte_carlo', payload.get('mc', False))
                       or payload.get('mc_draws'))
        if want_mc:
            raw_draws = (payload.get('mc_draws')
                         if payload.get('mc_draws') is not None
                         else payload.get('n_samples'))
            mc_draws = int(_as_float(raw_draws, 'mc_draws', 20000))
            if mc_draws < 100:
                raise ValueError('mc_draws must be >= 100')
            seed = int(_as_float(payload.get('seed'), 'seed', 0))
            gum, mc = drop3d.validated_surface_tension_uncertainty(
                delta_rho, radius_px, px_mm, bond,
                u_delta_rho=u_delta_rho,
                u_radius_px=u_radius,
                u_px_size_mm=u_px,
                u_bond=u_bond,
                mc_draws=mc_draws,
                seed=seed,
                k=k,
                gravity=gravity,
                u_gravity=u_gravity,
            )
            return jsonify({
                'ok': True,
                'gum': round_floats(to_jsonable(gum)),
                'monte_carlo': round_floats(to_jsonable(mc)),
            })

        gum = drop3d.surface_tension_uncertainty(
            delta_rho, radius_px, px_mm, bond,
            u_delta_rho=u_delta_rho,
            u_radius_px=u_radius,
            u_px_size_mm=u_px,
            u_bond=u_bond,
            k=k,
            gravity=gravity,
            u_gravity=u_gravity,
        )
        return jsonify({
            'ok': True,
            'gum': round_floats(to_jsonable(gum)),
            'monte_carlo': None,
        })
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 400


@science_bp.route('/api/science/conformal', methods=['POST'])
def science_conformal():
    payload = _json_payload()
    try:
        action = str(payload.get('action') or 'calibrate').strip().lower()
        scores = payload.get('scores')
        if not isinstance(scores, list) or not scores:
            raise ValueError('scores must be a non-empty list')
        scores_f = []
        for i, s in enumerate(scores):
            v = _as_float(s, f'scores[{i}]')
            if v is None:
                raise ValueError(f'scores[{i}] is missing')
            scores_f.append(v)
        alpha = _as_float(payload.get('alpha'), 'alpha', 0.05)
        if alpha is None or not (0.0 < alpha < 1.0):
            raise ValueError('alpha must be in (0, 1)')
        wo = payload.get('wo')
        if wo is not None and not isinstance(wo, list):
            raise ValueError('wo must be a list')

        cal = _conformal.calibrate(scores_f, alpha=alpha, wo=wo)
        out = {
            'ok': True,
            'action': action,
            'calibration': round_floats(to_jsonable(cal)),
            'required_n': int(_conformal.required_calibration_size(alpha)),
        }

        if action == 'calibrate':
            return jsonify(out)

        if action == 'predict':
            max_half_width = _as_float(payload.get('max_half_width'),
                                       'max_half_width', None)
            if max_half_width is None:
                raise ValueError(
                    'max_half_width is required: an interval without a '
                    'declared maximum width is never reported as usable')
            value = _as_float(payload.get('value'), 'value')
            if value is None:
                raise ValueError('value is required for a prediction')
            predict_wo = _as_float(payload.get('predict_wo'), 'predict_wo', None)
            interval = _conformal.predict_interval(cal, value, wo=predict_wo)
            width = _conformal.assess_width(interval, max_half_width)
            out['interval'] = round_floats(to_jsonable(interval))
            out['width'] = round_floats(to_jsonable(width))
            return jsonify(out)

        if action == 'exchangeability':
            new_scores = payload.get('new_scores')
            if not isinstance(new_scores, list) or not new_scores:
                raise ValueError('new_scores must be a non-empty list')
            new_f = []
            for i, s in enumerate(new_scores):
                v = _as_float(s, f'new_scores[{i}]')
                if v is None:
                    raise ValueError(f'new_scores[{i}] is missing')
                new_f.append(v)
            check = _conformal.exchangeability_check(cal, new_f, alpha=alpha)
            out['exchangeability'] = round_floats(to_jsonable(check))
            return jsonify(out)

        raise ValueError(f'unknown action {action!r}; expected calibrate, '
                         'predict or exchangeability')
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 400


@science_bp.route('/api/science/oscillation', methods=['POST'])
def science_oscillation():
    payload = _json_payload()
    try:
        if payload.get('synthetic'):
            synth_keys = ('frequency_hz', 'n_cycles', 'samples_per_cycle',
                          'area_mean', 'area_amplitude', 'gamma_mean',
                          'gamma_amplitude', 'delta_deg', 'instrument_lag_deg',
                          'area_drift_per_s', 'gamma_drift_per_s', 'noise_area',
                          'noise_gamma', 'seed')
            kwargs = {}
            for k in synth_keys:
                if payload.get(k) is not None:
                    val = payload[k]
                    if k in ('seed',):
                        kwargs[k] = int(float(val))
                    else:
                        kwargs[k] = float(val)
            t, area, gamma = drop3d.synthesise_oscillation(**kwargs)
        else:
            t = payload.get('t')
            area = payload.get('area')
            gamma = payload.get('gamma')
            if t is None or area is None or gamma is None:
                raise ValueError(
                    't, area and gamma are required unless synthetic:true')
            t = np.asarray(t, dtype=float)
            area = np.asarray(area, dtype=float)
            gamma = np.asarray(gamma, dtype=float)
            if t.ndim != 1 or area.ndim != 1 or gamma.ndim != 1:
                raise ValueError('t, area and gamma must be 1-D series')
            if not (len(t) == len(area) == len(gamma)):
                raise ValueError('t, area and gamma must have the same length')
            if len(t) < 4:
                raise ValueError('at least 4 samples are required')

        frequency_hz = _as_float(payload.get('frequency_hz'), 'frequency_hz', None)
        estimate = bool(payload.get('estimate_frequency', False))
        fit_lag = bool(payload.get('fit_instrument_lag', True))
        fit_freq = bool(payload.get('fit_frequency', False))

        result = drop3d.fit_oscillation(
            t, area, gamma,
            frequency_hz=frequency_hz,
            estimate_frequency=estimate,
            fit_instrument_lag=fit_lag,
            fit_frequency=fit_freq,
        )
        body = round_floats(to_jsonable(result))
        body['ok'] = bool(result.ok)
        return jsonify(body)
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 400


@science_bp.route('/api/science/dynamics/hazards', methods=['POST'])
def science_dynamics_hazards():
    payload = _json_payload()
    try:
        scenario = payload.get('scenario')
        if not scenario:
            raise ValueError(
                'scenario is required; known scenarios: '
                f'{list(drop3d.SCENARIOS)}')
        kwargs = {k: v for k, v in payload.items() if k != 'scenario'}
        report = drop3d.assess_dynamics(str(scenario), **kwargs)
        body = round_floats(to_jsonable(report))
        body['ok'] = bool(getattr(report, 'ok', True))
        return jsonify(body), (200 if body['ok'] else 400)
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 400


@science_bp.route('/api/science/dynamics/sliding', methods=['POST'])
def science_dynamics_sliding():
    payload = _json_payload()
    try:
        kind = str(payload.get('kind') or '').strip().lower()
        if not kind:
            raise ValueError(
                'kind is required; expected furmidge, hysteresis, capillary '
                'or cox_voinov')

        if kind == 'furmidge':
            width_m = _require_positive(payload.get('width_m'), 'width_m')
            gamma = _require_positive(payload.get('gamma_mN_m'), 'gamma_mN_m')
            theta_a = _as_float(payload.get('theta_a_deg'), 'theta_a_deg')
            theta_r = _as_float(payload.get('theta_r_deg'), 'theta_r_deg')
            if theta_a is None or theta_r is None:
                raise ValueError('theta_a_deg and theta_r_deg are required')
            k = _as_float(payload.get('k'), 'k', None)
            res = _dynamics.furmidge_force(
                width_m, gamma, theta_a, theta_r, k=k)
            body = round_floats(to_jsonable(res))
            body['ok'] = bool(getattr(res, 'ok', True))
            return jsonify(body)

        if kind == 'hysteresis':
            theta_a = _as_float(payload.get('theta_a_deg'), 'theta_a_deg')
            theta_r = _as_float(payload.get('theta_r_deg'), 'theta_r_deg')
            if theta_a is None or theta_r is None:
                raise ValueError('theta_a_deg and theta_r_deg are required')
            value = _dynamics.hysteresis(theta_a, theta_r)
            return jsonify({'ok': True, 'kind': kind,
                            'hysteresis_deg': round_floats(
                                to_jsonable(value))})

        if kind == 'capillary':
            viscosity = _require_positive(payload.get('viscosity_Pas'),
                                          'viscosity_Pas')
            velocity = _as_float(payload.get('velocity_m_s'), 'velocity_m_s')
            gamma = _require_positive(payload.get('gamma_mN_m'), 'gamma_mN_m')
            if velocity is None:
                raise ValueError('velocity_m_s is required')
            value = _dynamics.capillary_number(viscosity, velocity, gamma)
            return jsonify({'ok': True, 'kind': kind,
                            'ca': round_floats(to_jsonable(value)),
                            'capillary_number': round_floats(
                                to_jsonable(value))})

        if kind == 'cox_voinov':
            theta_s = _as_float(payload.get('theta_s_deg'), 'theta_s_deg')
            ca = _as_float(payload.get('ca'), 'ca')
            ln_b_over_a = _as_float(payload.get('ln_b_over_a'), 'ln_b_over_a')
            if theta_s is None or ca is None or ln_b_over_a is None:
                raise ValueError('theta_s_deg, ca and ln_b_over_a are required')
            mode = str(payload.get('mode') or 'advancing')
            res = _dynamics.cox_voinov_angle(
                theta_s, ca, ln_b_over_a, mode=mode)
            body = round_floats(to_jsonable(res))
            body['kind'] = kind
            body['ok'] = bool(res.get('ok', True)) if isinstance(res, dict) else True
            return jsonify(body)

        raise ValueError(
            f'unknown kind {kind!r}; expected furmidge, hysteresis, capillary '
            'or cox_voinov')
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 400
