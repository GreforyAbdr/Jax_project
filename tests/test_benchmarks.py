import pytest
from physics.model import ScalarTorsionModelJAX
from physics.reference import ScalarTorsionModel as OrigModel, HubbleParams
import numpy as np

def test_D1_article_benchmark():
    """Проверяем выводы статьи на трех моделях (включая ТОЧНУЮ из статьи)."""
    
    # 1. Гиперболическая модель (должна провалиться)
    model_cosh = ScalarTorsionModelJAX("a0 * cosh(a1 * x)", "test_cosh")
    x_cosh = np.array([-9.0, -0.8, np.log10(1.0), 1.0])
    chi2_cosh = float(model_cosh.chi2(x_cosh))
    assert chi2_cosh > 1e4, "cosh должна давать огромный chi2"
    
    # 2. ТОЧНАЯ формула из статьи: H = a0 + a1 * x**2 (парабола)
    model_para = ScalarTorsionModelJAX("a0 + a1 * x**2", "test_para")
    x_para = np.array([-9.0, -0.8, np.log10(1.0), 10.0])
    obs_para = model_para.compute_observables(x_para)
    
    assert obs_para is not None, "Парабола вернула None (не нашла конец инфляции)"
    assert np.isfinite(obs_para['ns']), 'ns не конечно'
    assert np.isfinite(obs_para['r']) and obs_para['r'] >= 0, 'r должен быть неотрицателен'
    assert obs_para['epsilon_I'] > 0, 'epsilon_I должен быть > 0'
    
    # Проверяем формулу ns = 1 + (n-4)*eps + 2*delta
    ns_formula = 1.0 + (-0.8 - 4.0) * obs_para['epsilon_I'] + 2.0 * obs_para['delta_I']
    assert abs(obs_para['ns'] - ns_formula) < 1e-6, 'ns не согласуется с формулой'

    # 3. Эвристика exp (которая случайно дает правильный ns)
    model_exp = ScalarTorsionModelJAX("a0 + a1 * exp(-a2 * x)", "test_exp")
    x_exp = np.array([-9.0, -0.8, np.log10(1.0), -0.5, 1.0])
    obs_exp = model_exp.compute_observables(x_exp)
    assert obs_exp is not None, "exp вернула None"
    assert abs(obs_exp['ns'] - 0.9693) < 0.01, "exp должна давать ns ~ 0.9693"

def test_D2_independent_implementation():
    eq = "pow(x,a0)"
    jax_model = ScalarTorsionModelJAX(eq, "test_D2")
    orig_model = OrigModel(eq, "test_D2_orig")
    x_test = np.array([-9.0, 1.5, np.log10(1.0)])
    chi2_jax = jax_model.chi2(x_test)
    params = HubbleParams(np.array([10**x_test[2]]), x_test[1], 10**x_test[0])
    chi2_orig = orig_model.chi_squared(params)
    # Используем относительную погрешность (rtol), так как chi2 огромный
    assert np.allclose(chi2_jax, chi2_orig, rtol=1e-4), f"chi2_jax={chi2_jax} != chi2_orig={chi2_orig}"
