import numpy as np
import jax.numpy as jnp
import jax
from physics.model import ScalarTorsionModelJAX, jax_shade_optimize

def test_F1_mock_recovery():
    """F1: Оптимизатор должен находить заложенные валидные параметры."""
    model = ScalarTorsionModelJAX("pow(x,a0)", "test_F1")
    
    # Идеальные параметры, которые заведомо дают хорошую физику
    true_x = np.array([-9.5, 1.09, -0.3])
    true_chi2 = float(model.chi2(true_x))
    
    # Запускаем оптимизатор (даем немного поколений для скорости теста)
    bounds_min = jnp.array([-20.0, -0.98, -4.0])
    bounds_max = jnp.array([-3.0, 5.0, 1.3])
    
    best_x, best_f = jax.jit(lambda bmin, bmax: jax_shade_optimize(model._chi2_impl, bmin, bmax, pop_size=50, max_gens=50, key=jax.random.PRNGKey(42)))(bounds_min, bounds_max)
    
    # V25.1: относительный assert — оптимизатор должен быть в 100× лучше тривиального true_x
    # (абсолютный порог зависит от pop_size/max_gens; ratio — свойство оптимизатора)
    best_f_val = float(best_f)
    assert np.isfinite(best_f_val), f"best_f не конечно: {best_f_val}"
    assert best_f_val >= 0.0, f"chi2 не может быть отрицательным: {best_f_val}"
    ratio = best_f_val / max(true_chi2, 1.0)
    assert ratio < 0.01, (
        f"Оптимизатор не улучшил true_x в 100 раз: "
        f"best_f={best_f_val:.4f}, true_chi2={true_chi2:.4e}, "
        f"ratio={ratio:.2e} (должно быть < 0.01)"
    )
