import pytest
import numpy as np
from physics.model import ScalarTorsionModelJAX

def test_de_sitter_limit():
    # Для де Ситтера H(x) = const. Используем a0 + a1*x, где a1 = 0.
    model = ScalarTorsionModelJAX("a0 + a1 * x", "test_de_sitter")
    # Параметры: log_lam=-9.0, n=0.0, a0=1.0 (log_a0=0), a1=0.0
    x_test = np.array([-9.0, 0.0, 0.0, 0.0])
    obs = model.compute_observables(x_test)
    
    # Для чистой космологической постоянной инфляция не заканчивается, 
    # поэтому phi_E не будет найден, и код вернет None (это правильно!)
    assert obs is None, "Для чистой константы инфляция не заканчивается, должен быть None"

def test_scale_invariance():
    # H(x) = x^2 и H(x) = 100 * x^2 должны давать одинаковые ns и r
    model1 = ScalarTorsionModelJAX("x**2", "test_m1")
    model2 = ScalarTorsionModelJAX("100 * x**2", "test_m2")
    
    obs1 = model1.compute_observables(np.array([-9.0, 0.0]))
    obs2 = model2.compute_observables(np.array([-9.0, 0.0]))
    
    assert obs1 is not None and obs2 is not None
    assert abs(obs1['ns'] - obs2['ns']) < 1e-6
    assert abs(obs1['r'] - obs2['r']) < 1e-6
