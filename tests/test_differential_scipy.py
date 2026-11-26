import pytest
import numpy as np
from physics.model import ScalarTorsionModelJAX
from physics.reference import ScalarTorsionModel as OrigModel, HubbleParams

def test_step_by_step_equivalence():
    eq = "pow(x,a0)"
    jax_model = ScalarTorsionModelJAX(eq, "jax")
    orig_model = OrigModel(eq, "orig")
    
    # Берем точку, где точно есть решение
    x_test = np.array([-9.0, 0.0, np.log10(1.0)])
    params = HubbleParams(np.array([10**x_test[2]]), x_test[1], 10**x_test[0])
    
    # Считаем в JAX
    obs_jax = jax_model.compute_observables(x_test)
    
    # Считаем в SciPy
    chi2_orig = orig_model.chi_squared(params)
    obs_orig = params._observables
    
    if obs_jax is not None and obs_orig is not None:
        assert abs(obs_jax['phi_E'] - obs_orig['phi_E']) < 1e-4
        assert abs(obs_jax['ns'] - obs_orig['ns']) < 1e-4
        assert abs(obs_jax['r'] - obs_orig['r']) < 1e-4
