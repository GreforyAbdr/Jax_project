import pytest
import numpy as np
from physics.model import ScalarTorsionModelJAX

def test_phi_E_parabola():
    # H(phi) = phi^2. Ожидаем phi_E = sqrt(8) = 2.828427 (положительный корень)
    model = ScalarTorsionModelJAX("x**2", "test_parabola")
    roots = model._find_phi_E(())
    phi_E = next((r for r in roots if np.isfinite(r) and r > 0), np.nan)

    assert abs(phi_E - 2.828427) < 1e-5, f"phi_E={phi_E}, ожидалось 2.828427"


def test_eps_delta_parabola():
    # На phi_E для H=phi^2: eps=1.0, delta=0.5
    model = ScalarTorsionModelJAX("x**2", "test_parabola")
    phi_E = 2.828427
    # ИСПРАВЛЕНО: передаем без параметров
    eps = float(model._eps(phi_E))
    delta = float(model._delta(phi_E))
    assert abs(eps - 1.0) < 1e-5, f"eps={eps}, ожидалось 1.0"
    assert abs(delta - 0.5) < 1e-5, f"delta={delta}, ожидалось 0.5"


def test_phi_E_cluster():
    model = ScalarTorsionModelJAX("a0 + a1 * x**2", "test_cluster")
    roots = model._find_phi_E((1.0, 10.0))
    pos = [r for r in roots if np.isfinite(r) and r > 0]
    assert len(pos) >= 2, f"Мало корней: {pos}"
    assert any(abs(r - 0.036) < 0.01 for r in pos), f"Нет ~0.036: {pos}"
    assert any(abs(r - 2.79) < 0.1 for r in pos), f"Нет ~2.79: {pos}"


def test_phi_E_negative_only():
    model = ScalarTorsionModelJAX("a0 - x", "test_neg")
    roots = model._find_phi_E((1.0,))
    finite = [r for r in roots if np.isfinite(r)]
    assert any(abs(r - (-0.414)) < 0.01 for r in finite), f"Нет ~-0.414: {finite}"


def test_phi_I_negative_branch():
    model = ScalarTorsionModelJAX("a0 - x", "neg")
    roots_neg = [r for r in model._find_phi_E((1.0,)) if np.isfinite(r) and r < 0]
    assert roots_neg, f"Не найден отрицательный phi_E для a0-x. Все корни: {model._find_phi_E((1.0,))}"
    phi_E = float(roots_neg[0])
    phi_I = float(model._find_phi_I(phi_E, (1.0,)))
    assert np.isfinite(phi_I)
    assert phi_I < phi_E, "Для H=a0-x инфляция должна идти в сторону более отрицательного phi"


def test_phi_I_newton_matches_brentq_negative_phiE():
    from scipy.optimize import brentq
    from physics.model import ScalarTorsionModelJAX, gl_integral_64, TARGET_N

    model = ScalarTorsionModelJAX("a0 - x", "neg")
    roots_neg = [r for r in model._find_phi_E((1.0,)) if np.isfinite(r) and r < 0]
    assert roots_neg, "Не найден отрицательный phi_E для a0-x"
    phi_E = float(roots_neg[0])
    phi_I = float(model._find_phi_I(phi_E, (1.0,)))

    def f_N(p):
        lo, hi = min(float(p), float(phi_E)), max(float(p), float(phi_E))
        return float(gl_integral_64(lambda q: model._integrand_N(q, (1.0,)), lo, hi)) - TARGET_N

    phi_ref = brentq(f_N, -100.0, phi_E - 1e-6, xtol=1e-12)
    assert np.isfinite(phi_I)
    assert abs(phi_I - phi_ref) < 1e-6 * abs(phi_ref), f"phi_I={phi_I} не совпадает с brentq={phi_ref}"
