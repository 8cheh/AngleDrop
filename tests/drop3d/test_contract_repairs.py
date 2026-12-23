"""Regression tests for the measurement-contract repairs."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

import drop3d.tensiometry as tensiometry  # noqa: E402
from drop3d.tensiometry import (  # noqa: E402
    pendant_fit_max_nfev,
    synthesise_pendant_drop,
    young_laplace_fit,
)
from drop3d.uncertainty import (  # noqa: E402
    UncertaintyResult,
    validated_surface_tension_uncertainty,
)


def test_fit_refuses_a_bond_interval_outside_the_selected_silhouette():
    pts = synthesise_pendant_drop(0.30, 150.0, (400.0, 700.0), n_per_branch=28)
    result = young_laplace_fit(pts, bond_bounds=(0.8, 1.0))
    assert not result.ok
    assert result.error_code == 'REJECT_ILL_CONDITIONED'


def test_fit_rejects_an_optimiser_at_the_unsupported_bond_ceiling(monkeypatch):
    pts = synthesise_pendant_drop(0.30, 150.0, (400.0, 700.0), n_per_branch=28)

    class BoundarySolution:
        x = np.array([0.60, 150.0, 400.0, 700.0, 0.0])
        active_mask = np.array([1, 0, 0, 0, 0])
        status = 1
        success = True
        nfev = 1
        message = 'converged at the boundary'

    monkeypatch.setattr(tensiometry, 'least_squares',
                        lambda *args, **kwargs: BoundarySolution())
    result = young_laplace_fit(pts, bond_bounds=(0.5, 0.7))
    assert not result.ok
    assert result.error_code == 'REJECT_ILL_CONDITIONED'
    assert result.error is not None and 'ceiling' in result.error


@pytest.mark.parametrize('status', [1, 2, 3, 4])
def test_optimizer_status_and_point_scaled_budget_are_reported(monkeypatch, status):
    pts = synthesise_pendant_drop(0.30, 150.0, (400.0, 700.0), n_per_branch=28)
    seen = {}

    class ConvergedAtBudget:
        active_mask = np.zeros(5, dtype=int)
        success = False  # status is authoritative, even at the evaluation limit
        message = 'termination tolerance reached'

        def __init__(self, x, max_nfev, status):
            self.x = np.asarray(x, dtype=float)
            self.nfev = max_nfev
            self.status = status

    def fake_least_squares(fun, x0, **kwargs):
        seen['max_nfev'] = kwargs['max_nfev']
        return ConvergedAtBudget(x0, kwargs['max_nfev'], status)

    monkeypatch.setattr(tensiometry, 'least_squares', fake_least_squares)
    result = young_laplace_fit(pts)

    assert result.ok
    assert result.optimizer_status == status
    assert result.nfev == result.max_nfev == seen['max_nfev']
    assert result.max_nfev == pendant_fit_max_nfev(pts.shape[1])
    payload = result.to_dict()
    assert payload['optimizer_status'] == status
    assert payload['optimizer_message'] == 'termination tolerance reached'
    assert payload['nfev'] == payload['max_nfev']


def test_pendant_fit_budget_uses_trf_scale_not_minpack_maxfev():
    values = [pendant_fit_max_nfev(n) for n in (1, 20, 160, 2000, 1_000_000)]
    assert values == sorted(values)
    assert pendant_fit_max_nfev(160) == 526
    assert pendant_fit_max_nfev(160) < 1000
    assert pendant_fit_max_nfev(2000) == 590
    assert pendant_fit_max_nfev(1_000_000) == 2000
    assert pendant_fit_max_nfev(160) < 160 * 100 + 100


@pytest.mark.parametrize('status', [0, -1, True, None, 1.0, 5])
def test_optimizer_rejects_non_success_status_even_if_success_flag_is_true(
        monkeypatch, status):
    pts = synthesise_pendant_drop(0.30, 150.0, (400.0, 700.0), n_per_branch=28)

    class NotConverged:
        x = np.array([0.30, 150.0, 400.0, 700.0, 0.0])
        active_mask = np.zeros(5, dtype=int)
        success = True
        nfev = 25
        message = 'test status is not an accepted TRF termination'

    NotConverged.status = status
    monkeypatch.setattr(tensiometry, 'least_squares', lambda *a, **k: NotConverged())
    result = young_laplace_fit(pts, max_nfev=25)

    assert not result.ok
    assert result.error_code == 'REJECT_NON_CONVERGENT'
    assert result.bond is None
    assert not np.isfinite(result.rms_px)
    assert result.to_dict()['rms_px'] is None
    assert result.optimizer_status == (status if isinstance(status, int)
                                       and not isinstance(status, bool) else None)
    assert result.nfev == result.max_nfev == 25
    assert 'nfev 25/25' in result.error
    assert result.to_dict()['optimizer_status'] == result.optimizer_status




def test_surface_tension_and_uncertainty_use_the_supplied_gravity():
    kwargs = dict(delta_rho=995.8, radius_px=150.0,
                  px_size_mm=0.01, bond=0.30)
    standard = tensiometry.surface_tension(**kwargs, gravity=9.80665)
    local = tensiometry.surface_tension(**kwargs, gravity=4.903325)
    assert local == pytest.approx(standard / 2.0)

    gum, mc = validated_surface_tension_uncertainty(
        **kwargs, gravity=4.903325, u_gravity=0.01,
        mc_draws=2000, seed=7)
    assert gum.value == pytest.approx(local)
    assert 'gravity' in gum.contributions
    assert gum.contributions['gravity'] == pytest.approx(1.0)
    assert mc.value == pytest.approx(local, rel=1e-3)
    assert mc.contributions.get('gravity', 0.0) == pytest.approx(1.0)
    with pytest.raises(ValueError, match='finite and positive'):
        tensiometry.surface_tension(**kwargs, gravity=0.0)


def test_zero_gravity_uncertainty_keeps_mc_keys_and_center(monkeypatch):
    captured = {}

    def fake_mc(func, inputs, **kwargs):
        captured.update(inputs)
        point = {name: mean for name, (mean, _) in inputs.items()}
        center = float(func(**point))
        return UncertaintyResult(value=center, std=0.0, lo=center, hi=center,
                                 method='deterministic test sampler')

    monkeypatch.setattr('drop3d.uncertainty.monte_carlo', fake_mc)
    kwargs = dict(delta_rho=995.8, radius_px=150.0,
                  px_size_mm=0.01, bond=0.30)
    gravity = 4.9
    gum, mc = validated_surface_tension_uncertainty(
        **kwargs, gravity=gravity, u_gravity=0.0, mc_draws=20)

    assert set(captured) == {'bond', 'delta_rho', 'px_size_mm', 'radius_px'}
    assert 'gravity' not in gum.contributions
    expected = tensiometry.surface_tension(**kwargs, gravity=gravity)
    assert gum.value == pytest.approx(expected)
    assert mc.value == pytest.approx(expected)


def test_validated_surface_tension_returns_gum_and_mc_results():
    gum, mc = validated_surface_tension_uncertainty(
        delta_rho=995.8,
        radius_px=150.0,
        px_size_mm=0.01,
        bond=0.30,
        u_delta_rho=0.5,
        u_radius_px=0.15,
        u_px_size_mm=0.00005,
        u_bond=0.003,
        mc_draws=2000,
        seed=17,
    )
    assert gum.value is not None and gum.std is not None
    assert mc.value is not None and mc.std is not None
    assert mc.lo is not None and mc.hi is not None
    assert gum.lo is not None and gum.hi is not None


def test_gum_interval_is_refused_when_mc_is_far_outside(monkeypatch):
    def fake_mc(*args, **kwargs):
        return UncertaintyResult(value=1.0e6, std=1.0,
                                 lo=1.0e6 - 1.0, hi=1.0e6 + 1.0,
                                 method='fake MC')

    monkeypatch.setattr('drop3d.uncertainty.monte_carlo', fake_mc)
    gum, _ = validated_surface_tension_uncertainty(
        delta_rho=995.8, radius_px=150.0, px_size_mm=0.01, bond=0.30,
        mc_draws=20)
    assert gum.lo is None and gum.hi is None
    assert any('refused' in warning for warning in gum.warnings)


def test_invalid_fit_has_a_machine_readable_code():
    result = young_laplace_fit(np.zeros((2, 3)))
    assert not result.ok
    assert result.error_code == 'REJECT_TOO_FEW_POINTS'
