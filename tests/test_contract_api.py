import pytest
import numpy as np
from physics.model import ScalarTorsionModelJAX, sanitize_for_json

def test_chi2_wrong_length():
    model = ScalarTorsionModelJAX("pow(x,a0)", "test_api")
    with pytest.raises(ValueError):
        model.chi2([-9.0]) # Не хватает параметров

def test_observables_dict_keys():
    model = ScalarTorsionModelJAX("pow(x,a0)", "test_api")
    obs = model.compute_observables(np.array([-9.0, 0.0, 0.0]))
    if obs is not None:
        required_keys = ['ns', 'r', 'log_As', 'phi_E', 'phi_I', 'f_inf', 'running_ns']
        for k in required_keys:
            assert k in obs, f"Ключ {k} отсутствует"

def test_sanitize_for_json():
    dirty = {"inf": float('inf'), "nan": float('nan'), "arr": np.array([1.0])}
    clean = sanitize_for_json(dirty)
    assert clean["inf"] is None
    assert clean["nan"] is None
    assert clean["arr"] == [1.0]
