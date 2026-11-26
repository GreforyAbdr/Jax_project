import pytest
import numpy as np
from physics.model import ScalarTorsionModelJAX

def test_below_min_n():
    model = ScalarTorsionModelJAX("pow(x,a0)", "test_n")
    # n = -0.99 меньше N_MIN = -0.98, поэтому должно вернуться None
    obs = model.compute_observables(np.array([-9.0, -0.99, 0.0]))
    assert obs is None, "n=-0.99 должен давать None (за пределами N_MIN=-0.98)"
def test_boundary_a0_zero():
    model = ScalarTorsionModelJAX("a0 * x", "test_a0")
    # a0 = 0 (10^-400 вызывает underflow в 0.0, должно вернуть None)
    obs = model.compute_observables(np.array([-9.0, 0.0, -400.0]))
    assert obs is None

def test_fuzz_random_equations():
    eqs = ["1/x", "sin(x)", "exp(exp(x))", "log(x)", "sqrt(x)", "pow(x,x)", "cos(x)/x"]
    for eq in eqs:
        try:
            model = ScalarTorsionModelJAX(eq, "fuzz")
            model.compute_observables(np.array([-9.0, 0.0, 0.0]))
        except Exception as e:
            pytest.fail(f"Fuzz упал на {eq} с ошибкой {e}")
