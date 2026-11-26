import pytest
import numpy as np
from physics.model import ScalarTorsionModelJAX

def test_B2_continuity():
    """B2: Плавное изменение n не должно давать скачков в ns и r."""
    model = ScalarTorsionModelJAX("pow(x,a0)", "test_B2")
    
    # Сканируем параметр n от -0.8 до 1.0
    n_vals = np.linspace(-0.8, 1.0, 10)
    ns_list = []
    r_list = []
    
    for n in n_vals:
        # Фиксируем lambda и a0
        x_test = np.array([-9.0, n, np.log10(0.5)])
        obs = model.compute_observables(x_test)
        if obs is not None:
            ns_list.append(obs['ns'])
            r_list.append(obs['r'])
        else:
            pytest.fail(f"Для n={n} модель не смогла найти корни (None)")

    # Проверяем, что нет резких скачков (разница между соседними точками)
    ns_diff = np.abs(np.diff(ns_list))
    r_diff = np.abs(np.diff(r_list))
    
    assert np.max(ns_diff) < 0.05, f"Обнаружен скачок в ns: {np.max(ns_diff)}"
    assert np.max(r_diff) < 0.1, f"Обнаружен скачок в r: {np.max(r_diff)}"
