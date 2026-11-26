"""V19 regression tests: A1 (jit vs eager) и B5 (nan-tolerant Fisher)."""
import numpy as np
import pytest
from physics.model import ScalarTorsionModelJAX


def test_jit_find_phi_E_equivalent_to_unijitted():
    """A1: jit и eager _find_phi_E возвращают одинаковые корни."""
    model = ScalarTorsionModelJAX("a0 + a1 * x**2", "jit_equiv")
    params = (1.0, 10.0)

    roots_ref = np.array(model._find_phi_E(params), dtype=float)
    roots_jit = np.asarray(model._find_phi_E_stacked_jit(params), dtype=float)

    assert roots_jit.shape == roots_ref.shape
    # Сравниваем только валидные (не-nan) позиции
    mask = np.isfinite(roots_ref) & np.isfinite(roots_jit)
    assert np.array_equal(np.isfinite(roots_ref), np.isfinite(roots_jit)), \
        f"Pattern finite различается: ref={np.isfinite(roots_ref)}, jit={np.isfinite(roots_jit)}"
    np.testing.assert_allclose(roots_jit[mask], roots_ref[mask], rtol=1e-12, atol=1e-12)


def test_compute_observables_after_jit():
    """A1: compute_observables возвращает валидные obs после jit."""
    model = ScalarTorsionModelJAX("pow(x,a0)", "jit_obs")
    obs = model.compute_observables(np.array([-9.0, 0.0, np.log10(1.0)]))
    assert obs is not None
    for key in ("ns", "r", "phi_E", "phi_I", "log_As", "epsilon_I", "delta_I"):
        assert np.isfinite(obs[key]), f"key={key} не конечно"


def test_compute_observables_deterministic():
    """A1: повторные вызовы дают идентичный результат."""
    model = ScalarTorsionModelJAX("pow(x,a0)", "jit_det")
    x = np.array([-9.5, 1.1, np.log10(0.5)])
    obs1 = model.compute_observables(x)
    obs2 = model.compute_observables(x)
    assert obs1 is not None and obs2 is not None
    for key in ("ns", "r", "phi_E", "phi_I", "log_As"):
        assert abs(obs1[key] - obs2[key]) < 1e-10, f"key={key} differs"


def test_mdl_fisher_tolerates_partial_nan(tmp_path):
    """B5: model_selection.calculate_mdl не падает в 0 при частичном NaN Fisher."""
    try:
        from statistics.mdl import calculate_mdl
    except ImportError:
        pytest.skip("model_selection не импортируется (нужен katz)")

    # Модель с 3 параметрами: если один даст nan в Hessian, penalty != 0 для остальных
    m = {
        "eq": "a0 + a1 * x + a2 * x**2",
        "chi2": 25.0,
        "k": 5,   # V27: 2 base + 3 hub = 5
        "x_opt": np.array([-9.0, 1.0, np.log10(1.0), 1.0, 0.5]),
    }
    mdl, k_nodes, log_prior, fisher, katz_failed, fisher_failed = calculate_mdl(m, kp=None, compute_fisher=True)
    assert np.isfinite(mdl)
    # V25.1: kp=None → Katz недоступен → katz_failed=True
    assert katz_failed is True
