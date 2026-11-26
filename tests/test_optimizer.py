import jax.numpy as jnp
import numpy as np
import jax
from physics.model import ScalarTorsionModelJAX, jax_shade_optimize

def test_F3_golden_test():
    model = ScalarTorsionModelJAX("pow(x,a0)", "test_F3")
    bounds_min = jnp.array([-20.0, -0.98, -4.0])
    bounds_max = jnp.array([-3.0, 5.0, 1.3])
    best_x, best_f = jax.jit(lambda bmin, bmax: jax_shade_optimize(model._chi2_impl, bmin, bmax, pop_size=100, max_gens=100, key=jax.random.PRNGKey(42)))(bounds_min, bounds_max)
    assert float(best_f) < 10.0
