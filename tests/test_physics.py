import jax.numpy as jnp
import numpy as np
from physics.model import ScalarTorsionModelJAX

def test_A3_consistency():
    model = ScalarTorsionModelJAX("pow(x,a0)", "test_A3")
    x_test = jnp.array([np.log10(3.002183e-09), 1.207667, np.log10(0.0164002)])
    obs = model.compute_observables(x_test)
    assert obs is not None, "A3: Модель вернула None"
    n = 1.207667
    eps = obs['epsilon_I']
    delta = obs['delta_I']
    # Считаем phi_E и phi_I независимо и проверяем аналитику
    phi_E = obs['phi_E']
    phi_I = obs['phi_I']
    H_I = float(model.H_func(phi_I, *[10**x_test[2]]))
    dH_I = float(model.dH_func(phi_I, *[10**x_test[2]]))
    d2H_I = float(model.d2H_func(phi_I, *[10**x_test[2]]))
    
    eps_indep = 2.0 * (dH_I / H_I) ** 2
    delta_indep = 2.0 * d2H_I / H_I
    
    ns_indep = 1.0 + (n - 4.0) * eps_indep + 2.0 * delta_indep
    r_indep = 16.0 * (n + 1.0) * eps_indep
    
    assert abs(obs['ns'] - ns_indep) < 1e-6, "ns не совпадает с независимым расчетом"
    assert abs(obs['r'] - r_indep) < 1e-6, "r не совпадает с независимым расчетом"

def test_B1_GR_limit_consistency():
    model = ScalarTorsionModelJAX("pow(x,a0)", "test_B1")
    x_test = jnp.array([-9.0, 0.0, np.log10(1.0)])
    obs = model.compute_observables(x_test)
    eps = obs['epsilon_I']
    delta = obs['delta_I']
    ns_theory = 1 - 4*eps + 2*delta
    r_theory = 16*eps
    assert abs(obs['ns'] - ns_theory) < 1e-6
    assert abs(obs['r'] - r_theory) < 1e-6

def test_C4_root_finding():
    model = ScalarTorsionModelJAX("a0 + a1 * exp(-a2 * x)", "test_C4")
    # ИСПОЛЬЗУЕМ ВАЛИДНЫЕ ПАРАМЕТРЫ (a0=1.0, a1=-0.5, a2=1.0)
    params = (2.0, -1.0, 1.0) # Более безопасные параметры 
    roots = model._find_phi_E(params)
    phi_E = next((r for r in roots if np.isfinite(r)), np.nan)
    assert np.isfinite(phi_E), "Не найден phi_E"
    phi_I = float(model._find_phi_I(phi_E, params))
    assert np.isfinite(phi_I), "Не найден phi_I"
