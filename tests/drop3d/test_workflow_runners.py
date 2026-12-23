"""Tests for the concrete workflow runners.

These exercise the *seams* the runners add on top of the individual modules: the
five-stage recording, the frame/unit handling, the refusal vocabulary and the
JSON contract.  Every positive case is a synthetic fixture whose answer is known
by construction, so "it recovered the planted value" is checkable rather than
merely "it returned a number".

What a passing test does **not** mean: that the pipelines are accurate on real
photographs.  A real image has to be segmented upstream and enter through the
``contour`` stage; nothing here models segmentation, specular reflection or a
tilted substrate.
"""
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from drop3d import AIR_DENSITY  # noqa: E402
from drop3d.workflows.fixtures import (  # noqa: E402
    pendant_fixture,
    sessile_fixture,
    spherical_cap,
)
from drop3d.workflows.inputs import DEFAULT_GRAVITY_M_S2  # noqa: E402
from drop3d.workflows.manifest import (  # noqa: E402
    FRAME_BASELINE_RZ,
    FRAME_IMAGE_PX,
    METHOD_CONTACT_ANGLE,
    METHOD_INTERFACIAL_TENSION,
    GeometryHints,
    PhysicalMetadata,
    SampleRecord,
)
from drop3d.workflows.results import (  # noqa: E402
    STATUS_INVALID,
    STATUS_NOT_READY,
    STATUS_OK,
    STATUS_UNSUPPORTED,
    to_json,
)
from drop3d.workflows.runners import (  # noqa: E402
    run_contact_angle,
    run_fixture,
    run_interfacial_tension,
)
from drop3d.workflows.stages import STAGE_ORDER  # noqa: E402
from drop3d.younglaplace import YoungLaplaceShape  # noqa: E402

# Water against air, chosen so the planted gamma lands near 72 mN/m -- inside
# the plausibility window QC enforces -- and the drop volume is consistent with
# the fitted shape so the validity volume-binding gate can actually pass.
DELTA_RHO = 998.0 - AIR_DENSITY
GAMMA_TARGET_MN_M = 72.0
BOND = 0.35
RADIUS_PX = 60.0
NEEDLE_MM = 1.5


# ------------------------------------------------------------------- helpers
def _sessile_record(fixture, *, geometry=None):
    return SampleRecord(
        sample_id=f'synthetic-{fixture.name}', group_id=f'synthetic-{fixture.name}',
        method=METHOD_CONTACT_ANGLE, path=f'synthetic/{fixture.name}',
        metadata=PhysicalMetadata(), geometry=geometry or fixture.geometry)


def _pendant_record(fixture, *, metadata=None, geometry=None):
    expected = fixture.expected
    if metadata is None:
        metadata = PhysicalMetadata(
            delta_rho_kg_m3=expected.get('delta_rho_kg_m3'),
            px_size_mm=expected.get('px_size_mm'),
            needle_diameter_mm=expected.get('needle_diameter_mm'),
            volume_m3=expected.get('volume_m3'),
            gravity_m_s2=expected.get('gravity_m_s2'))
    return SampleRecord(
        sample_id=f'synthetic-{fixture.name}', group_id=f'synthetic-{fixture.name}',
        method=METHOD_INTERFACIAL_TENSION, path=f'synthetic/{fixture.name}',
        metadata=metadata, geometry=geometry or GeometryHints(frame=FRAME_IMAGE_PX))


def _good_pendant_fixture(gravity_m_s2=9.80665):
    """A pendant fixture whose volume matches the shape the fit will recover.

    ``pendant_fixture`` leaves the volume as a free parameter, so a default
    volume is not bindable to the fitted profile and the validity gate rightly
    rejects it.  A *good* synthetic trial therefore has to plant a consistent
    volume; that consistency is the point of the volume-binding check.
    """
    r0_m = math.sqrt(GAMMA_TARGET_MN_M * 1e-3 * BOND
                     / (DELTA_RHO * gravity_m_s2))
    px_size_mm = r0_m * 1000.0 / RADIUS_PX
    shape = YoungLaplaceShape(BOND, invert=True)
    volume_m3 = shape.volume(0.92 * shape.s_max) * r0_m ** 3
    return pendant_fixture(
        bond=BOND, radius_px=RADIUS_PX, px_size_mm=px_size_mm,
        delta_rho_kg_m3=DELTA_RHO, needle_diameter_mm=NEEDLE_MM,
        volume_m3=volume_m3, gravity_m_s2=gravity_m_s2)


_GOOD_PENDANT_RUN = None


def _good_pendant_run():
    """Cache the expensive pendant trial across tests."""
    global _GOOD_PENDANT_RUN
    if _GOOD_PENDANT_RUN is None:
        _GOOD_PENDANT_RUN = run_fixture(_good_pendant_fixture())
    return _GOOD_PENDANT_RUN


def _asymmetric_contour(axis_x=160.0, baseline_y=220.0):
    """A contour whose left cap is 60 deg and right cap is 120 deg."""
    left, _, _ = spherical_cap(60.0, 100.0)
    _, right, _ = spherical_cap(120.0, 100.0)

    def place(branch):
        return np.column_stack([axis_x + branch[:, 0], baseline_y - branch[:, 1]])

    return np.vstack([place(left), place(right)])


def _stages(run):
    return tuple(outcome.stage for outcome in run.stages)


# ------------------------------------------------------------- contact angle
def test_contact_angle_good_sample_completes_five_stages():
    fixture = sessile_fixture(contact_angle_deg=95.0)
    run = run_contact_angle(_sessile_record(fixture), fixture.points_nx2())

    assert _stages(run) == STAGE_ORDER
    assert run.status == STATUS_OK and run.ok
    assert run.samples[0].status == STATUS_OK
    assert run.samples[0].qc_verdict in ('pass', 'warn')
    payload = run.samples[0].payload()
    assert payload['published'] is True
    assert abs(payload['theta_deg'] - 95.0) < 1e-3
    # both branch angles and the asymmetry are kept, not collapsed to the mean
    assert payload['theta_left_deg'] is not None
    assert payload['theta_right_deg'] is not None
    assert payload['asymmetry_deg'] is not None
    assert 'fit' in run.diagnostics and 'qc' in run.diagnostics


def test_contact_angle_recovers_planted_angle_across_shapes():
    for theta in (30.0, 60.0, 95.0, 120.0, 150.0):
        fixture = sessile_fixture(contact_angle_deg=theta)
        run = run_contact_angle(_sessile_record(fixture), fixture.points_nx2())
        assert run.status == STATUS_OK, (theta, run.reason)
        got = run.samples[0].payload()['theta_deg']
        assert got is not None and abs(got - theta) < 1e-3, (theta, got)


def test_contact_angle_asymmetric_geometry_is_qc_rejected():
    fixture = sessile_fixture(contact_angle_deg=95.0)
    run = run_contact_angle(_sessile_record(fixture), _asymmetric_contour())

    assert run.status == STATUS_INVALID
    assert run.stage('qc').status == STATUS_OK
    assert run.stage('qc').diagnostics['verdict'] == 'reject'
    payload = run.samples[0].payload()
    assert payload['theta_deg'] is None
    # the fit itself (both branch angles) is retained for diagnosis
    assert run.samples[0].diagnostics['fit']['left']['angle_deg'] is not None
    assert run.samples[0].diagnostics['fit']['right']['angle_deg'] is not None


def test_contact_angle_missing_points_is_not_ready():
    fixture = sessile_fixture(contact_angle_deg=95.0)
    run = run_contact_angle(_sessile_record(fixture), None)

    assert run.status == STATUS_NOT_READY
    assert run.stage('input').status == STATUS_NOT_READY
    assert run.stage('contour').status == 'skipped'
    assert all(o.status == 'skipped' for o in run.stages[1:])
    assert run.samples[0].status == STATUS_NOT_READY


def test_contact_angle_one_sided_contour_is_not_ready():
    fixture = sessile_fixture(contact_angle_deg=95.0)
    points = fixture.points_nx2()
    right_only = points[points[:, 0] >= fixture.geometry.axis]
    run = run_contact_angle(_sessile_record(fixture), right_only)

    assert run.stage('contour').status == STATUS_NOT_READY
    assert run.status == STATUS_NOT_READY
    assert run.samples[0].payload() == {}


def test_contact_angle_unsupported_method_is_unsupported():
    fixture = sessile_fixture(contact_angle_deg=95.0)
    run = run_contact_angle(_sessile_record(fixture), fixture.points_nx2(),
                            method='ellipse')
    assert run.stage('input').status == STATUS_UNSUPPORTED
    assert run.status == STATUS_UNSUPPORTED


def test_contact_angle_missing_geometry_hints_is_not_ready():
    fixture = sessile_fixture(contact_angle_deg=95.0)
    record = _sessile_record(fixture, geometry=GeometryHints(frame=FRAME_IMAGE_PX))
    run = run_contact_angle(record, fixture.points_nx2())
    assert run.stage('input').status == STATUS_NOT_READY
    assert run.status == STATUS_NOT_READY


def test_contact_angle_bad_contour_never_publishes_a_number():
    fixture = sessile_fixture(contact_angle_deg=95.0)
    points = fixture.points_nx2().copy()
    points[:, 1] -= 20.0  # lift the drop so it no longer reaches the substrate
    run = run_contact_angle(_sessile_record(fixture), points)

    assert run.status != STATUS_OK
    assert run.samples[0].payload().get('theta_deg') is None
    if run.stage('qc').status == STATUS_OK:
        assert run.stage('qc').diagnostics['verdict'] == 'reject'
    assert json.loads(run.to_json())['status'] == run.status


# --------------------------------------------------------- interfacial tension
def test_interfacial_tension_good_sample_recovers_gamma():
    run = _good_pendant_run()
    fixture = _good_pendant_fixture()

    assert _stages(run) == STAGE_ORDER
    assert run.status == STATUS_OK and run.ok
    payload = run.samples[0].payload()
    assert payload['published'] is True
    rel = abs(payload['gamma_mN_m'] - fixture.expected['gamma_mN_m']) \
        / fixture.expected['gamma_mN_m']
    assert rel < 0.01, (payload['gamma_mN_m'], fixture.expected['gamma_mN_m'])
    assert abs(payload['bond'] - fixture.expected['bond']) < 0.02 * fixture.expected['bond']
    assert payload['worthington'] is not None and payload['worthington'] > 0.1
    # the fixture answers and notes travel with the run
    assert 'fixture' in run.diagnostics
    assert run.diagnostics['expected']['gamma_mN_m'] == fixture.expected['gamma_mN_m']


def test_interfacial_tension_propagates_manifest_gravity_to_gamma_and_qc():
    gravity = 4.903325
    fixture = _good_pendant_fixture(gravity_m_s2=gravity)
    run = run_fixture(fixture)

    assert run.status == STATUS_OK and run.ok
    payload = run.samples[0].payload()
    assert payload['gamma_mN_m'] == pytest.approx(GAMMA_TARGET_MN_M, rel=0.01)
    assert payload['gravity_m_s2'] == pytest.approx(gravity)
    assert run.inputs['gravity_m_s2'] == pytest.approx(gravity)
    assert run.diagnostics['validity']['checks']
    assert next(check for check in run.diagnostics['validity']['checks']
                if check['name'] == 'gravity')['value'] == pytest.approx(
                    gravity, abs=1e-5)
    # the resolved g is retained in the published payload, the run inputs and
    # the input stage's describe(...) view, not only inside the fit that used it
    stage_input = run.stage('input').diagnostics
    assert stage_input['resolved_gravity_m_s2'] == pytest.approx(gravity)
    assert stage_input['parameters']['gravity_m_s2']['value'] == pytest.approx(gravity)


def test_interfacial_tension_default_gravity_matches_the_library_value():
    """A record that states no gravity takes the library default, and passing
    that same default explicitly gives the identical measurement."""
    fixture = _good_pendant_fixture()
    explicit = run_fixture(fixture)
    record = _pendant_record(fixture, metadata=PhysicalMetadata(
        delta_rho_kg_m3=fixture.expected['delta_rho_kg_m3'],
        px_size_mm=fixture.expected['px_size_mm'],
        needle_diameter_mm=fixture.expected['needle_diameter_mm'],
        volume_m3=fixture.expected['volume_m3'],
        gravity_m_s2=None))
    default = run_interfacial_tension(record, fixture.points)

    assert default.status == STATUS_OK and default.ok
    payload = default.samples[0].payload()
    assert payload['gravity_m_s2'] == pytest.approx(DEFAULT_GRAVITY_M_S2)
    assert default.inputs['gravity_m_s2'] == pytest.approx(DEFAULT_GRAVITY_M_S2)
    assert payload['gamma_mN_m'] == pytest.approx(
        explicit.samples[0].payload()['gamma_mN_m'], rel=1e-9)


def test_interfacial_tension_missing_metadata_is_not_ready():
    fixture = _good_pendant_fixture()
    record = _pendant_record(fixture, metadata=PhysicalMetadata(),
                             geometry=GeometryHints(frame=FRAME_IMAGE_PX))
    run = run_interfacial_tension(record, fixture.points)

    assert run.stage('input').status == STATUS_NOT_READY
    assert run.status == STATUS_NOT_READY
    assert 'delta_rho_kg_m3' in run.stage('input').diagnostics['missing']


def test_interfacial_tension_wrong_frame_is_not_ready():
    fixture = _good_pendant_fixture()
    record = _pendant_record(fixture, geometry=GeometryHints(frame=FRAME_BASELINE_RZ))
    run = run_interfacial_tension(record, fixture.points)
    assert run.stage('input').status == STATUS_NOT_READY
    assert run.status == STATUS_NOT_READY


def test_interfacial_tension_too_few_profile_points_is_not_ready():
    fixture = _good_pendant_fixture()
    run = run_interfacial_tension(_pendant_record(fixture),
                                  np.asarray(fixture.points, float)[:, :5])
    assert run.stage('contour').status == STATUS_NOT_READY
    assert run.status == STATUS_NOT_READY


def test_interfacial_tension_one_sided_profile_is_qc_rejected():
    fixture = _good_pendant_fixture()
    points = np.asarray(fixture.points, float)
    apex_x = fixture.expected['apex_px'][0]
    right_only = points[:, points[0] >= apex_x]
    run = run_interfacial_tension(_pendant_record(fixture), right_only)

    assert run.status == STATUS_INVALID
    assert run.stage('qc').status == STATUS_OK
    assert run.samples[0].payload()['gamma_mN_m'] is None
    assert 'REJECT_ONE_SIDED' in run.stage('qc').diagnostics['validity_codes']
    # the fit is retained even though its gamma was refused
    assert run.samples[0].diagnostics['fit']


def test_interfacial_tension_bad_profile_is_qc_rejected_and_serialises():
    fixture = _good_pendant_fixture()
    line = np.linspace([0.0, 0.0], [10.0, 200.0], 120).T
    run = run_interfacial_tension(_pendant_record(fixture), line)

    assert run.status == STATUS_INVALID
    assert run.samples[0].payload()['gamma_mN_m'] is None
    assert run.stage('fit').status == STATUS_OK  # the fit ran; it just refused
    assert run.stage('qc').diagnostics['verdict'] == 'reject'
    # the infinite residual of the non-converged fit must not poison the JSON
    blob = json.loads(run.to_json())
    assert blob['status'] == STATUS_INVALID


# ------------------------------------------------------------- fixture running
def test_run_fixture_dispatches_on_expected_keys():
    sessile = run_fixture(sessile_fixture(contact_angle_deg=95.0))
    assert sessile.workflow == 'contact_angle'
    assert 'fixture' in sessile.diagnostics and 'expected' in sessile.diagnostics
    assert any('synthetic plumbing' in n for n in sessile.notes)
    assert sessile.samples[0].payload()['theta_deg'] is not None

    pendant = _good_pendant_run()
    assert pendant.workflow == 'interfacial_tension'
    assert 'fixture' in pendant.diagnostics
    assert any('synthetic' in n for n in pendant.notes)


# -------------------------------------------------------------- housekeeping
def test_every_stage_records_frame_method_and_source():
    fixture = sessile_fixture(contact_angle_deg=95.0)
    record = _sessile_record(fixture)
    run = run_contact_angle(record, fixture.points_nx2())
    for outcome in run.stages:
        assert outcome.diagnostics.get('source') == record.sample_id, outcome.stage
        assert outcome.diagnostics.get('method'), outcome.stage
        assert 'frame' in outcome.diagnostics, outcome.stage


def test_runs_are_strict_json_safe():
    sessile = run_fixture(sessile_fixture(contact_angle_deg=95.0))
    pendant = _good_pendant_run()
    for run in (sessile, pendant):
        text = run.to_json()
        assert 'NaN' not in text and 'Infinity' not in text
        assert json.loads(text) == json.loads(to_json(run))


def test_sample_to_dict_exposes_the_measurement_at_top_level():
    run = _good_pendant_run()
    blob = run.samples[0].to_dict()
    assert blob['method'] == METHOD_INTERFACIAL_TENSION
    assert blob['gamma_mN_m'] is not None
    assert blob['stages'] and len(blob['stages']) == len(STAGE_ORDER)


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    bad = 0
    for fn in fns:
        try:
            fn()
            print(f'  PASS  {fn.__name__}')
        except AssertionError as exc:
            bad += 1
            print(f'  FAIL  {fn.__name__}: {exc}')
    print(f'{len(fns) - bad}/{len(fns)} passed')
    sys.exit(1 if bad else 0)
