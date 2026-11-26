import pytest
import numpy as np
from scipy.integrate import quad
from physics.model import brentq_jax, gl_integral_64, ScalarTorsionModelJAX
import jax.numpy as jnp

def test_brentq_convergence():
    f = lambda x: x**2 - 4.0
    res10 = brentq_jax(f, 0.0, 4.0, n_iter=10)
    res20 = brentq_jax(f, 0.0, 4.0, n_iter=20)
    # Ошибка должна падать
    assert abs(res20 - 2.0) < abs(res10 - 2.0)
    assert abs(res20 - 2.0) < 1e-5

def test_gl_integral_accuracy():
    model = ScalarTorsionModelJAX("x**2", "test_gl")
    f = lambda x: jnp.sin(x)
    res_gl = float(gl_integral_64(f, 0.0, np.pi))
    res_scipy, _ = quad(np.sin, 0, np.pi)
    assert abs(res_gl - res_scipy) < 1e-10


def test_brentq_nan_returns_nan():
    from physics.model import brentq_jax
    f = lambda x: jnp.where(x > 1.0, jnp.nan, x - 2.0)
    assert not jnp.isfinite(brentq_jax(f, 0.0, 3.0, n_iter=20))


def test_brentq_mid_nan_returns_nan():
    from physics.model import brentq_jax
    f = lambda x: jnp.where((x > 0.5) & (x < 1.5), jnp.nan, x - 1.0)
    assert not jnp.isfinite(brentq_jax(f, 0.0, 2.0, n_iter=20))


def test_brentq_clean_interval_still_works():
    from physics.model import brentq_jax
    f = lambda x: x - 1.0
    r = brentq_jax(f, 0.0, 2.0, n_iter=60)
    assert jnp.isfinite(r)
    assert abs(r - 1.0) < 1e-8
